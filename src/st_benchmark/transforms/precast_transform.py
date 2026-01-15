import os
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.adata_transform import AdataTransform


class PRECASTTransform(AdataTransform):
    """
    PRECAST transform using direct data passing to R script.
    
    This transform implements PRECAST by passing data directly to the R script
    via CSV files, avoiding the need for rpy2 integration.
    
    Parameters
    ----------
    batch_key : str
        Key for batch information in adata.obs
    label_key : str
        Key for label information in adata.obs
    modality : str, default="visium"
        Spatial transcriptomics modality
    device : str, default="cuda"
        Device to use for computation (not used in R-based implementation)
    max_epochs : int, default=10
        Maximum number of epochs for training
    model_kwargs : dict, optional
        Additional keyword arguments for the PRECAST model
    num_workers : int, default=31
        Number of workers for data loading (not used in R-based implementation)
    K : int, default=7
        Number of clusters for PRECAST algorithm
    gene_number : int, default=2000
        Number of genes to select for analysis
    selectGenesMethod : str, default="HVGs"
        Method for gene selection ("HVGs", "common")
    r_script_path : str, default="st-benchmark/src/st_benchmark/models/precast.R"
        Path to the R script
    temp_dir : str, default=None
        Temporary directory for data files (auto-created if None)
    num_cores : int, default=None
        Number of CPU cores to use for PRECAST analysis (auto-detected if None)
    num_cores_sparkx : int, default=None
        Number of CPU cores to use for SPARK-X gene selection (auto-detected if None)
    **kwargs
        Additional keyword arguments
    """

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        modality: str = "visium",
        device="cuda",
        max_epochs=10,
        model_kwargs=None,
        num_workers: int = 31,
        gene_number: int = 3000,
        selectGenesMethod: str = "HVGs",
        r_script_path: str = "st-benchmark/src/st_benchmark/models/precast.R",
        temp_dir: str = None,
        num_cores: int = None,
        num_cores_sparkx: int = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.DATA_BATCH_KEY = batch_key
        self.DATA_LABEL_KEY = label_key
        self.label_key = label_key
        self.modality = modality
        self.device = device
        self.max_epochs = max_epochs
        self.model_kwargs = model_kwargs or {}
        self.num_workers = num_workers
        self.K = None
        self.gene_number = gene_number
        self.selectGenesMethod = selectGenesMethod
        self.r_script_path = r_script_path
        self.temp_dir = temp_dir or tempfile.mkdtemp(prefix="precast_direct_")
        self.num_cores = num_cores or self._detect_num_cores()
        self.num_cores_sparkx = num_cores_sparkx or self._detect_num_cores()

        self.do_plot_losses = False
        self.original_cols = None
        self.train_adata_list = None
        self.train_indices = None
        self.is_fitted = False
        self.adata = None
        self.embeddings = None
        self.clusters = None

        # Create temp directory if it doesn't exist
        os.makedirs(self.temp_dir, exist_ok=True)

    def _detect_num_cores(self):
        """Detect number of available CPU cores from environment."""
        try:
            # Try to get from environment variables first
            if 'SLURM_CPUS_PER_TASK' in os.environ:
                cores = int(os.environ['SLURM_CPUS_PER_TASK'])
                logger.info(f"Detected {cores} cores from SLURM_CPUS_PER_TASK")
                return cores
            elif 'OMP_NUM_THREADS' in os.environ:
                cores = int(os.environ['OMP_NUM_THREADS'])
                logger.info(f"Detected {cores} cores from OMP_NUM_THREADS")
                return cores
            elif 'NUM_CORES' in os.environ:
                cores = int(os.environ['NUM_CORES'])
                logger.info(f"Detected {cores} cores from NUM_CORES")
                return cores
            else:
                # Fall back to os.cpu_count()
                cores = os.cpu_count() or 4
                logger.info(f"Auto-detected {cores} cores using os.cpu_count()")
                return cores
        except (ValueError, TypeError):
            logger.warning("Could not detect number of cores, using default of 4")
            return 4

    def _prepare_training_data(self, train_dataset):
        """
        Prepare training data from MultiDatasetSplit for PRECAST.
        Creates AnnData objects for each sample_id with visium counts and spatial data.
        
        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset with different modalities
            
        Returns
        -------
        list
            List of AnnData objects for each sample_id
        """
        adata_list = []

        # Get sample_ids from the metadata
        sample_ids = train_dataset.labels_dataframes["celltype"]["sample_id"].unique()
        logger.info(f"Found {len(sample_ids)} unique samples: {sample_ids}")

        # Get visium count data and spatial data
        visium_data = train_dataset.get_x("visium")
        spatial_data = train_dataset.features_dataframes["spatial"]

        # Process each sample
        for sample_id in sample_ids:
            logger.info(f"Processing sample: {sample_id}")

            # Get indices for this sample
            sample_mask = train_dataset.labels_dataframes["celltype"]["sample_id"] == sample_id

            # Get visium counts for this sample
            sample_counts = visium_data[sample_mask]

            # Get spatial coordinates for this sample
            sample_spatial = spatial_data[sample_mask]

            # Get metadata for this sample
            sample_metadata = train_dataset.labels_dataframes["celltype"][sample_mask].copy()

            # Ensure all data uses the same index (from spatial data)
            sample_spatial_df = pd.DataFrame(sample_spatial, index=spatial_data.index[sample_mask])
            sample_metadata.index = spatial_data.index[sample_mask]

            # Create AnnData object for this sample
            adata = ad.AnnData(
                X=sample_counts,  # sample_counts is already a sparse matrix
                obs=sample_metadata,
                obsm={"spatial": sample_spatial_df},
            )
            adata.var_names = train_dataset._ds_features['visium'].columns
            adata.obs_names = visium_data.index[sample_mask]

            adata_list.append(adata)
            logger.info(f"Created AnnData for sample {sample_id}: {adata.n_obs} cells, {adata.n_vars} features")

        return adata_list

    def _prepare_transform_data(self, batch):
        """
        Prepare transform data from MultiDatasetSplit for PRECAST.
        """
        adata_list = []

        features = batch["features"]
        # Get sample_ids from the metadata
        sample_ids = np.unique(features["metadata"][..., 0])
        logger.info(f"Found {len(sample_ids)} unique samples: {sample_ids}")

        # Get visium count data and spatial data
        visium_data = features["visium"]
        spatial_data = features["spatial"]

        # Process each sample
        for sample_id in sample_ids:
            logger.info(f"Processing sample: {sample_id}")
            sample_mask = features["metadata"][..., 0] == sample_id
            sample_counts = visium_data[sample_mask]
            sample_counts.index = visium_data.index[sample_mask]
            sample_metadata = pd.DataFrame(features["metadata"][sample_mask].copy(), index=visium_data.index[sample_mask])
            sample_metadata.index = visium_data.index[sample_mask]
            sample_metadata.columns = ["sample_id", "dominantcelltype"]
            sample_spatial = spatial_data[sample_mask]
            sample_spatial_df = pd.DataFrame(sample_spatial, index=visium_data.index[sample_mask])
            sample_spatial_df.columns = ["imagerow", "imagecol"]

            # Create AnnData object for this sample
            adata = ad.AnnData(
                X=sample_counts,  # sample_counts is already a sparse matrix
                obs=sample_metadata,
                obsm={"spatial": sample_spatial_df},
            )
            adata.var_names = visium_data.columns
            adata.obs_names = visium_data.index[sample_mask]

            adata_list.append(adata)
            logger.info(f"Created AnnData for sample {sample_id}: {adata.n_obs} cells, {adata.n_vars} features")

        return adata_list

    def _save_data_to_csv(self, adata_list, prefix):
        """
        Save list of AnnData objects to CSV files for R script.
        
        Parameters
        ----------
        adata_list : list
            List of AnnData objects to save
        prefix : str
            Prefix for the output files
            
        Returns
        -------
        list
            List of (counts_file, coords_file) tuples for each sample
        """
        file_pairs = []

        for i, adata in enumerate(adata_list):
            # Save count matrix (spots x genes)
            counts_file = os.path.join(self.temp_dir, f"{prefix}_sample_{i}_counts.csv")
            counts_df = pd.DataFrame(
                adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
                index=adata.obs_names,
                columns=adata.var_names
            )
            counts_df.to_csv(counts_file)

            # Save spatial coordinates
            coords_file = os.path.join(self.temp_dir, f"{prefix}_sample_{i}_coords.csv")
            coords_df = pd.DataFrame(
                adata.obsm['spatial'],
                index=adata.obs_names
            )
            coords_df.to_csv(coords_file)

            file_pairs.append((counts_file, coords_file))

        return file_pairs

    def _run_r_script(self, file_pairs, output_dir):
        """
        Run the R script for PRECAST analysis.
        
        Parameters
        ----------
        file_pairs : list
            List of (counts_file, coords_file) tuples
        output_dir : str
            Directory to save output files
            
        Returns
        -------
        str
            Path to the output directory
        """
        # Get R script path
        r_script_path = os.path.join(os.getcwd(), self.r_script_path)
        if not os.path.exists(r_script_path):
            # Try relative to project root
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
            r_script_path = os.path.join(project_root, self.r_script_path)
            if not os.path.exists(r_script_path):
                raise FileNotFoundError(f"R script not found at: {r_script_path}")

        # Get Rscript executable
        rscript_path = os.path.join(sys.prefix, "bin", "Rscript")
        if not os.path.exists(rscript_path):
            rscript_path = "Rscript"  # Try system Rscript

        # Prepare arguments: all file pairs + output_dir + parameters
        args = []
        for counts_file, coords_file in file_pairs:
            args.extend([counts_file, coords_file])
        args.extend([output_dir, str(self.K), str(self.gene_number), str(self.max_epochs), str(self.num_cores), str(self.num_cores_sparkx)])

        logger.info(f"Running PRECAST R script with {len(file_pairs)} samples...")
        logger.info(f"R script path: {r_script_path}")
        logger.info(f"Rscript executable: {rscript_path}")
        logger.info(f"Output will be saved to: {output_dir}")
        logger.info(f"Arguments: {args}")

        try:
            # Run the R script with real-time output logging
            process = subprocess.Popen(
                [rscript_path, r_script_path] + args,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # Merge stderr into stdout
                cwd=os.getcwd(),
                bufsize=1,  # Line buffered
                universal_newlines=True
            )

            # Read and log output line by line in real-time
            stdout_lines = []
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    line = output.strip()
                    stdout_lines.append(line)
                    # Print R script output directly without logger formatting for better readability
                    print(f"R: {line}")

            # Wait for process to complete and get return code
            return_code = process.wait()

            if return_code == 0:
                logger.info("R script completed successfully")
            else:
                logger.error(f"R script failed with exit code: {return_code}")
                raise RuntimeError(f"PRECAST R script failed with exit code: {return_code}")

        except Exception as err:
            logger.error(f"Error running R script: {err}")
            raise RuntimeError(f"PRECAST R script failed: {err}")

        return output_dir

    def fit(self, train_dataset: MultiDatasetSplit):
        """
        Fit the PRECAST model using the R script.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset.

        Returns
        -------
        self : PRECASTTransform
            The fitted PRECASTTransform object.
        """
        super().fit(train_dataset)
        logger.info("Setting up PRECAST model using direct R script...")

        # Prepare training data from the dataset
        adata_list = self._prepare_training_data(train_dataset)
        logger.info(f"Successfully prepared {len(adata_list)} AnnData objects from training data")

        # Set K from deconvolution fractions
        self.K = train_dataset.features_dataframes["deconvolution_fractions"].shape[1]
        logger.info(f"Using K={self.K} clusters for PRECAST")

        if adata_list:
            logger.info(f"Using {len(adata_list)} samples for PRECAST training")

            # Save data to CSV files
            file_pairs = self._save_data_to_csv(adata_list, "train")

            # Prepare output directory
            output_dir = os.path.join(self.temp_dir, "precast_output")

            # Run R script
            self._run_r_script(file_pairs, output_dir)

            # Load results
            embeddings_file = os.path.join(output_dir, "precast_embeddings.csv")
            clusters_file = os.path.join(output_dir, "precast_clusters.csv")

            if os.path.exists(embeddings_file):
                self.embeddings = pd.read_csv(embeddings_file, index_col=0)
                logger.info(f"Loaded PRECAST embeddings with shape: {self.embeddings.shape}")

                original_indices = train_dataset.get_dataframe_indices()
                missing_indices = set(original_indices) - set(self.embeddings.index)
                if missing_indices:
                    logger.info(f"Found {len(missing_indices)} dropped spots, adding them back with zeros")

                    # Create zero embeddings for missing spots
                    zero_embeddings = pd.DataFrame(
                        0,  # Fill with zeros
                        index=list(missing_indices),
                        columns=self.embeddings.columns
                    )

                    self.embeddings = pd.concat([self.embeddings, zero_embeddings])
                    self.embeddings = self.embeddings.reindex(original_indices)
                    logger.info(f"Restored embeddings shape: {self.embeddings.shape}")
            else:
                raise FileNotFoundError(f"PRECAST embeddings file not found: {embeddings_file}")

            if os.path.exists(clusters_file):
                self.clusters = pd.read_csv(clusters_file, index_col=0)
                logger.info(f"Loaded PRECAST clusters with shape: {self.clusters.shape}")
            else:
                raise FileNotFoundError(f"PRECAST clusters file not found: {clusters_file}")

            # Store training data info
            self.train_adata_list = adata_list
            self.is_fitted = True

            logger.info("PRECAST model training completed using direct R script")
        else:
            raise ValueError("No valid modalities found in training dataset")

        return self

    def transform(self, batch: types.Batch):
        """
        Transform the batch using the fitted PRECAST model.

        Parameters
        ----------
        batch : types.Batch
            The batch to transform.

        Returns
        -------
        types.Batch
            The transformed batch with PRECAST embeddings
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before transforming")

        logger.info("Applying PRECAST transformations to batch using direct R script")

        # For now, we'll use the training embeddings
        # In a full implementation, you might want to run PRECAST on the new batch
        # and align the embeddings, but for simplicity we'll use the training results
        if self.embeddings is not None:
            latent = self.embeddings

            # Add PRECAST embeddings to the batch features
            batch["features"][f"{self.modality}_aligned"] = latent

            # Add PRECAST results to batch metadata
            if hasattr(batch, 'metadata'):
                batch.metadata['precast_clusters'] = self.K
                batch.metadata['precast_gene_number'] = self.gene_number
                batch.metadata['precast_max_epochs'] = self.max_epochs
        else:
            raise ValueError("No PRECAST embeddings available")

        return batch

    def get_latent(self, adata=None, indices=None):
        """
        Get latent representation from the fitted PRECAST model.
        
        Parameters
        ----------
        adata : AnnData, optional
            AnnData object to get latent representation for
        indices : array-like, optional
            Indices to get latent representation for
            
        Returns
        -------
        np.ndarray
            Latent representation
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting latent representation")

        if self.embeddings is not None:
            return self.embeddings.values
        else:
            raise ValueError("No PRECAST embeddings available")

    def get_clusters(self, adata=None, indices=None):
        """
        Get cluster assignments from the fitted PRECAST model.
        
        Parameters
        ----------
        adata : AnnData, optional
            AnnData object to get cluster assignments for
        indices : array-like, optional
            Indices to get cluster assignments for
            
        Returns
        -------
        np.ndarray
            Cluster assignments
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting cluster assignments")

        if self.clusters is not None:
            return self.clusters.values.flatten()
        else:
            raise ValueError("No PRECAST cluster assignments available")

    def get_model_summary(self):
        """
        Get a summary of the fitted PRECAST model.
        
        Returns
        -------
        dict
            Model summary information
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting model summary")

        summary = {
            "K": self.K,
            "gene_number": self.gene_number,
            "selectGenesMethod": self.selectGenesMethod,
            "max_epochs": self.max_epochs,
            "num_cores": self.num_cores,
            "num_cores_sparkx": self.num_cores_sparkx,
            "is_fitted": self.is_fitted,
            "n_samples": len(self.train_adata_list) if self.train_adata_list else 0,
            "total_cells": sum(adata.n_obs for adata in self.train_adata_list) if self.train_adata_list else 0,
            "embeddings_shape": self.embeddings.shape if self.embeddings is not None else None,
            "clusters_shape": self.clusters.shape if self.clusters is not None else None
        }

        return summary

    def __del__(self):
        """Clean up temporary files."""
        if hasattr(self, 'temp_dir') and self.temp_dir and os.path.exists(self.temp_dir):
            try:
                import shutil
                shutil.rmtree(self.temp_dir)
                logger.info(f"Cleaned up temporary directory: {self.temp_dir}")
            except Exception as e:
                logger.warning(f"Could not clean up temporary directory {self.temp_dir}: {e}")


