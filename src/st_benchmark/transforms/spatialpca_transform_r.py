import os
import subprocess
import sys
import tempfile

import anndata as ad
import pandas as pd
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.adata_transform import AdataTransform


class SpatialPCATransformR(AdataTransform):
    """
    SpatialPCA transform using direct data passing to R script.
    
    This transform implements SpatialPCA by passing data directly to the R script
    via CSV files, avoiding the need to create Visium-like directory structures.
    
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
        Maximum number of epochs for training (not used in SpatialPCA)
    model_kwargs : dict, optional
        Additional keyword arguments for the SpatialPCA model
    num_workers : int, default=31
        Number of workers for data loading (not used in R-based implementation)
    gene_number : int, default=3000
        Number of genes to select for analysis
    sparkversion : str, default="spark"
        Version of SPARK to use for gene selection ("spark" or "sparkx")
    numCores_spark : int, default=None
        Number of cores to use for SPARK analysis (auto-detected if None)
    kerneltype : str, default="gaussian"
        Type of kernel to use ("gaussian")
    bandwidthtype : str, default="Silverman"
        Type of bandwidth selection ("SJ" for small datasets, "Silverman" for large datasets).
        Silverman is recommended for larger datasets as SJ can produce NA values.
    SpatialPCnum : int, default=20
        Number of spatial principal components to estimate
    min_spots : int, default=20
        Minimum number of spots per sample
    min_features : int, default=20
        Minimum number of features per spot
    r_script_path : str, default="st-benchmark/src/st_benchmark/models/spatialpca.R"
        Path to the R script
    temp_dir : str, default=None
        Temporary directory for data files (auto-created if None)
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
        sparkversion: str = "spark",
        numCores_spark: int = None,
        kerneltype: str = "gaussian",
        bandwidthtype: str = "Silverman",
        SpatialPCnum: int = 20,
        min_spots: int = 20,
        min_features: int = 20,
        r_script_path: str = "st-benchmark/src/st_benchmark/models/spatialpca.R",
        temp_dir: str = None,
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
        self.gene_number = gene_number
        self.sparkversion = sparkversion
        self.numCores_spark = numCores_spark or self._detect_num_cores()
        self.kerneltype = kerneltype
        self.bandwidthtype = bandwidthtype
        self.SpatialPCnum = SpatialPCnum
        self.min_spots = min_spots
        self.min_features = min_features
        self.r_script_path = r_script_path
        self.temp_dir = temp_dir or tempfile.mkdtemp(prefix="spatialpca_direct_")

        self.is_fitted = False
        self.train_adata = None
        self.train_indices = None
        self.adata = None
        self.do_plot_losses = False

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
        Prepare training data from MultiDatasetSplit for SpatialPCA.
        Creates a single AnnData object with all samples combined.
        
        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset with different modalities
            
        Returns
        -------
        AnnData
            Combined AnnData object for all samples
        """
        logger.info("Preparing training data for SpatialPCA...")

        # Get visium count data and spatial data
        visium_data = train_dataset.get_x("visium")
        spatial_data = train_dataset.features_dataframes["spatial"]

        # Get metadata
        metadata = train_dataset.labels_dataframes["celltype"].copy()

        # Ensure all data uses the same index
        metadata.index = visium_data.index
        spatial_df = pd.DataFrame(spatial_data, index=visium_data.index)

        # Create combined AnnData object
        adata = ad.AnnData(
            X=visium_data,  # visium_data is already a sparse matrix
            obs=metadata,
            obsm={"spatial": spatial_df},
        )
        adata.var_names = train_dataset._ds_features['visium'].columns
        adata.obs_names = visium_data.index

        logger.info(f"Created combined AnnData: {adata.n_obs} spots, {adata.n_vars} features")

        return adata

    def _prepare_transform_data(self, batch):
        """
        Prepare transform data from batch for SpatialPCA.
        """
        logger.info("Preparing transform data for SpatialPCA...")

        features = batch["features"]

        # Get visium count data and spatial data
        visium_data = features["visium"]
        spatial_data = features["spatial"]

        # Get metadata
        metadata = pd.DataFrame(features["metadata"], index=visium_data.index)
        metadata.columns = ["sample_id", "dominantcelltype"]

        # Create spatial dataframe
        spatial_df = pd.DataFrame(spatial_data, index=visium_data.index)
        spatial_df.columns = ["imagerow", "imagecol"]

        # Create AnnData object
        adata = ad.AnnData(
            X=visium_data,  # visium_data is already a sparse matrix
            obs=metadata,
            obsm={"spatial": spatial_df},
        )
        adata.var_names = visium_data.columns
        adata.obs_names = visium_data.index

        logger.info(f"Created transform AnnData: {adata.n_obs} spots, {adata.n_vars} features")

        return adata

    def _save_data_to_csv(self, adata, prefix):
        """
        Save AnnData to CSV files for R script.
        
        Parameters
        ----------
        adata : AnnData
            AnnData object to save
        prefix : str
            Prefix for the output files
            
        Returns
        -------
        tuple
            (counts_file, coords_file) paths
        """
        # Save count matrix (spots x genes)
        counts_file = os.path.join(self.temp_dir, f"{prefix}_counts.csv")
        counts_df = pd.DataFrame(
            adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
            index=adata.obs_names,
            columns=adata.var_names
        )
        counts_df.to_csv(counts_file)

        # Save spatial coordinates
        coords_file = os.path.join(self.temp_dir, f"{prefix}_coords.csv")
        coords_df = pd.DataFrame(
            adata.obsm['spatial'],
            index=adata.obs_names
        )
        coords_df.to_csv(coords_file)

        return counts_file, coords_file

    def _run_r_script(self, counts_file, coords_file, output_file):
        """
        Run the R script for SpatialPCA analysis.
        
        Parameters
        ----------
        counts_file : str
            Path to counts CSV file
        coords_file : str
            Path to coordinates CSV file
        output_file : str
            Path to output CSV file
            
        Returns
        -------
        str
            Path to the output CSV file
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

        # Prepare arguments
        args = [
            counts_file,
            coords_file,
            str(self.SpatialPCnum),
            str(self.gene_number),
            str(self.numCores_spark),
            output_file,
            self.bandwidthtype  # Pass bandwidth type to R script
        ]

        logger.info(f"Running SpatialPCA R script with {self.numCores_spark} cores...")
        logger.info(f"R script path: {r_script_path}")
        logger.info(f"Rscript executable: {rscript_path}")
        logger.info(f"Output will be saved to: {output_file}")
        logger.info(f"Bandwidth type: {self.bandwidthtype}")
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
                    # Log R script output through logger AND print for real-time visibility
                    logger.info(f"R: {line}")
                    print(f"R: {line}")

            # Wait for process to complete and get return code
            return_code = process.wait()

            if return_code == 0:
                logger.info("R script completed successfully")
            else:
                logger.error(f"R script failed with exit code: {return_code}")
                
                # Check for specific error codes
                if return_code == -9:
                    logger.error("=" * 80)
                    logger.error("PROCESS KILLED (Exit code -9 = SIGKILL)")
                    logger.error("This typically indicates OUT OF MEMORY (OOM) - the process was killed by the OS.")
                    logger.error("")
                    logger.error("For large datasets (>50k spots), eigen decomposition requires significant RAM.")
                    logger.error("Suggestions:")
                    logger.error("  1. Increase available RAM or use a machine with more memory")
                    logger.error("  2. Reduce SpatialPCnum (currently using default)")
                    logger.error("  3. Consider processing smaller subsets of the data")
                    logger.error("=" * 80)
                
                # Log ALL output for debugging (not just last 20 lines)
                if stdout_lines:
                    logger.error(f"Full R script output ({len(stdout_lines)} lines):")
                    for i, line in enumerate(stdout_lines, 1):
                        logger.error(f"  [{i}] {line}")
                    # Also show last 30 lines for quick reference
                    logger.error(f"\nLast 30 lines of R output:")
                    for line in stdout_lines[-30:]:
                        logger.error(f"  {line}")
                else:
                    logger.error("No output captured from R script")
                
                error_msg = f"SpatialPCA R script failed with exit code: {return_code}"
                if return_code == -9:
                    error_msg += " (Out of Memory - process killed by OS)"
                raise RuntimeError(error_msg)

        except Exception as err:
            logger.error(f"Error running R script: {err}")
            raise RuntimeError(f"SpatialPCA R script failed: {err}")

        return output_file

    def fit(self, train_dataset: MultiDatasetSplit):
        """
        Fit the SpatialPCA model using the R script.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset.

        Returns
        -------
        self : SpatialPCATransformDirect
            The fitted SpatialPCATransformDirect object.
        """
        super().fit(train_dataset)
        logger.info("Setting up SpatialPCA model using direct R script...")

        # Prepare training data from the dataset
        adata = self._prepare_training_data(train_dataset)
        logger.info(f"Successfully prepared training data with {adata.n_obs} spots and {adata.n_vars} features")

        # Save data to CSV files
        counts_file, coords_file = self._save_data_to_csv(adata, "train")

        # Prepare output file
        output_file = os.path.join(self.temp_dir, "train_spatialpca_output.csv")

        # Run R script
        self._run_r_script(counts_file, coords_file, output_file)

        # Load results
        if os.path.exists(output_file):
            self.spatial_pcs = pd.read_csv(output_file, sep="\t", index_col=0, header=None)
            logger.info(f"Loaded SpatialPCA results with shape: {self.spatial_pcs.shape}")
        else:
            raise FileNotFoundError(f"SpatialPCA output file not found: {output_file}")

        # Store training data info
        self.train_adata = adata
        self.train_spot_names = list(adata.obs_names)
        self.is_fitted = True

        logger.info("SpatialPCA model training completed using direct R script")
        return self

    def transform(self, batch: types.Batch):
        """
        Transform the batch using the fitted SpatialPCA model.

        Parameters
        ----------
        batch : types.Batch
            The batch to transform.

        Returns
        -------
        types.Batch
            The transformed batch with SpatialPCA embeddings
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before transforming")

        logger.info("Applying SpatialPCA transformations to batch using direct R script")

        # Get the AnnData object for this batch
        adata_val = self._prepare_transform_data(batch)

        # Save data to CSV files
        counts_file, coords_file = self._save_data_to_csv(adata_val, "transform")

        # Prepare output file
        output_file = os.path.join(self.temp_dir, "transform_spatialpca_output.csv")

        # Run R script for this batch
        self._run_r_script(counts_file, coords_file, output_file)

        # Load results
        if os.path.exists(output_file):
            spatial_pcs = pd.read_csv(output_file, sep="\t", index_col=0, header=None)
            logger.info(f"Loaded batch SpatialPCA results with shape: {spatial_pcs.shape}")
        else:
            raise FileNotFoundError(f"SpatialPCA output file not found: {output_file}")

        # Align results with batch spot names
        current_spot_names = list(adata_val.obs_names)
        aligned_pcs = spatial_pcs.reindex(current_spot_names)

        # Fill missing values with zeros (shouldn't happen if R script works correctly)
        aligned_pcs = aligned_pcs.fillna(0)

        # Add SpatialPCA embeddings to the batch features
        batch["features"][f"{self.modality}_aligned"] = aligned_pcs.values

        # Add SpatialPCA results to batch metadata
        if hasattr(batch, 'metadata'):
            batch.metadata['spatialpca_gene_number'] = self.gene_number
            batch.metadata['spatialpca_sparkversion'] = self.sparkversion
            batch.metadata['spatialpca_SpatialPCnum'] = self.SpatialPCnum
            batch.metadata['spatialpca_num_cores'] = self.numCores_spark

        return batch

    def get_latent(self, adata=None, indices=None):
        """
        Get latent representation from the fitted SpatialPCA model.
        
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

        if hasattr(self, 'spatial_pcs'):
            return self.spatial_pcs.values
        else:
            raise ValueError("No spatial principal components available")

    def get_model_summary(self):
        """
        Get a summary of the fitted SpatialPCA model.
        
        Returns
        -------
        dict
            Model summary information
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting model summary")

        summary = {
            "gene_number": self.gene_number,
            "sparkversion": self.sparkversion,
            "numCores_spark": self.numCores_spark,
            "kerneltype": self.kerneltype,
            "bandwidthtype": self.bandwidthtype,
            "SpatialPCnum": self.SpatialPCnum,
            "min_spots": self.min_spots,
            "min_features": self.min_features,
            "is_fitted": self.is_fitted,
            "n_spots": self.train_adata.n_obs if self.train_adata else 0,
            "n_genes": self.train_adata.n_vars if self.train_adata else 0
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
