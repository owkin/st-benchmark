"""Wrapper class for the FastMNN correction model using R batchelor package."""

import anndata
import numpy as np
import pandas as pd
from loguru import logger
from st_benchmark.core import types
from rpy2 import robjects
from rpy2.robjects.packages import importr
# Note: In rpy2 3.6+, activate/deactivate are deprecated
# Numpy conversion is enabled by default, so we don't need to call activate/deactivate

from st_benchmark.transforms.adata_transform import AdataTransform


class FastMNNAlignmentTransform(AdataTransform):
    """
    FastMNN alignment transform using R batchelor package.
    
    This transform uses the fastMNN function from the R batchelor package
    to perform mutual nearest neighbors correction for batch effects.
    
    Parameters
    ----------
    batch_key : str, default="batch"
        Key in adata.obs containing batch information.
    k : int, default=20
        Number of nearest neighbors to consider when identifying MNNs.
    prop_k : float, optional
        Proportion of cells in each dataset to use for MNN searching.
    cos_norm : bool, default=True
        Whether to perform cosine normalization on input data prior to PCA.
    ndist : float, default=3
        Threshold beyond which neighbours are ignored when computing correction vectors.
    d : int, default=50
        Number of dimensions to use for dimensionality reduction.
    deferred : bool, default=True
        Whether to defer centering/scaling.
    auto_merge : bool, default=False
        Whether to automatically identify the best merge order.
    min_batch_skip : float, default=0
        Minimum batch effect magnitude to skip correction.
    subset_row : list, optional
        Subset of genes to use for correction.
    correct_all : bool, default=False
        Whether to return corrected values for all genes.
    assay_type : str, default="logcounts"
        Assay type to use for correction.
    verbose : bool, default=True
        Whether to print verbose output.
    """

    def __init__(
        self,
        modality: str = "rnaseq",
        DATA_BATCH_KEY: str = "sample_id",
        DATA_LABEL_KEY: str = "celltype",
        k=20,
        prop_k=None,
        cos_norm=True,
        ndist=3,
        d=50,
        deferred=True,
        auto_merge=False,
        min_batch_skip=0,
        subset_row=None,
        correct_all=False,
        assay_type="logcounts",
        verbose=True,
        **kwargs
    ):
        super().__init__(modality=modality, DATA_BATCH_KEY=DATA_BATCH_KEY, DATA_LABEL_KEY=DATA_LABEL_KEY, **kwargs)
        # The parent class sets self.batch_key and self.label_key, but we need to use the original names
        # for compatibility with the parent class methods
        self.DATA_BATCH_KEY = DATA_BATCH_KEY
        self.DATA_LABEL_KEY = DATA_LABEL_KEY
        self.k = k
        self.prop_k = prop_k
        self.cos_norm = cos_norm
        self.ndist = ndist
        self.d = d
        self.deferred = deferred
        self.auto_merge = auto_merge
        self.min_batch_skip = min_batch_skip
        self.subset_row = subset_row
        self.correct_all = correct_all
        self.assay_type = assay_type
        self.verbose = verbose

        # Initialize R packages
        self.base = importr('base')
        self.utils = importr('utils')

        self.do_plot_losses = False
        # Try to load batchelor package
        try:
            self.base.suppressPackageStartupMessages(self.base.library("batchelor"))
            self.fastMNN = self.base.get("fastMNN")
            logger.info("Successfully loaded batchelor package")
        except Exception as e:
            logger.error(f"Failed to load batchelor package: {e}")
            logger.info("Please install batchelor using: BiocManager::install('batchelor')")
            raise

    def _prepare_data_for_fastmnn(self, adata_list):
        """
        Prepare data for fastMNN analysis.
        
        Parameters
        ----------
        adata_list : list
            List of AnnData objects for each batch.
            
        Returns
        -------
        list
            List of R matrices ready for fastMNN.
        """
        r_matrices = []

        for i, adata in enumerate(adata_list):

            # Get expression matrix (genes x cells)
            if hasattr(adata.X, 'toarray'):
                expr_matrix = adata.X.toarray().T  # Transpose to genes x cells
            else:
                expr_matrix = adata.X.T

            # Get gene names and cell names
            gene_names = list(adata.var_names)
            cell_names = list(adata.obs_names)

            # Create R matrix with dimnames
            # In rpy2 3.6+, numpy conversion is enabled by default, so we don't need activate/deactivate
            r_matrix = robjects.r.matrix(
                robjects.FloatVector(expr_matrix.flatten()),
                nrow=expr_matrix.shape[0],
                ncol=expr_matrix.shape[1],
                byrow=True,
                dimnames=robjects.r.list(
                    robjects.StrVector(gene_names),
                    robjects.StrVector(cell_names)
                )
            )

            r_matrices.append(r_matrix)

            # Clean up temporary dense array to free memory
            del expr_matrix

        return r_matrices

    def transform(self, batch: types.Batch) -> types.Batch:
        """
        Apply FastMNN correction to the data.
        
        Parameters
        ----------
        batch : types.Batch
            Input batch data.
            
        Returns
        -------
        types.Batch
            Batch with corrected embeddings added to features.
        """
        # First get the AnnData object from the parent class
        adata = super().transform(batch)

        logger.info("Starting FastMNN correction...")

        # Check if batch information is available
        if self.batch_key not in adata.obs.columns:
            raise ValueError(f"Batch key '{self.batch_key}' not found in adata.obs")

        # Split data by batch
        batch_values = adata.obs[self.batch_key].unique()
        logger.info(f"Found {len(batch_values)} batches: {batch_values}")

        adata_list = []
        for batch_val in batch_values:
            batch_adata = adata[adata.obs[self.batch_key] == batch_val].copy()
            adata_list.append(batch_adata)

        # Prepare data for R
        logger.info("Preparing data for R fastMNN...")
        r_matrices = self._prepare_data_for_fastmnn(adata_list)

        # Prepare arguments for fastMNN
        fastmnn_args = {
            'k': self.k,
            'cos.norm': self.cos_norm,
            'ndist': self.ndist,
            'd': self.d,
            'deferred': self.deferred,
            'auto.merge': self.auto_merge,
            'min.batch.skip': self.min_batch_skip,
            'correct.all': self.correct_all,
            'assay.type': self.assay_type
        }

        # Add optional arguments
        if self.prop_k is not None:
            fastmnn_args['prop.k'] = self.prop_k
        if self.subset_row is not None:
            fastmnn_args['subset.row'] = robjects.StrVector(self.subset_row)

        # Call fastMNN
        logger.info("Calling R fastMNN function...")
        try:
            # Pass matrices as separate arguments
            fastmnn_result = self.fastMNN(*r_matrices, **fastmnn_args)
            logger.info("FastMNN correction completed successfully!")
        except Exception as e:
            logger.error(f"Error in fastMNN: {e}")
            raise

        # Extract corrected data
        logger.info("Extracting corrected data...")

        # Get corrected embeddings from SingleCellExperiment object
        # Try different ways to access the reduced dimensions
        try:
            # Method 1: Try to get reducedDims slot
            reduced_dims = fastmnn_result.do_slot("reducedDims")
            corrected_embeddings = np.array(reduced_dims.rx2("corrected"))
        except:
            try:
                # Method 2: Try to call reducedDim function
                reduced_dim_fn = self.base.get("reducedDim")
                corrected_embeddings = np.array(reduced_dim_fn(fastmnn_result, "corrected"))
            except:
                # Method 3: Fallback to reconstructed expression matrix
                logger.warning("Could not access reduced dimensions, using reconstructed expression matrix")
                corrected_embeddings = np.array(fastmnn_result.rx2('reconstructed')).T

        # Get cell order from the result (we'll use this to match with original metadata)
        # Just get the number of cells to ensure we have the right order
        n_cells = corrected_embeddings.shape[0]
        logger.info(f"Corrected embeddings shape: {corrected_embeddings.shape}")

        # Create corrected AnnData with embeddings
        # Use original cell names and metadata in the same order
        corrected_adata = anndata.AnnData(
            X=corrected_embeddings,  # Use corrected embeddings (cells x dimensions)
            obs=adata.obs.copy(),  # Copy original metadata in the same order
            var=pd.DataFrame(index=[f"PC_{i}" for i in range(corrected_embeddings.shape[1])])
        )

        logger.info(f"FastMNN correction completed. Output shape: {corrected_embeddings.shape}")

        # Add corrected embeddings to the batch features
        batch["features"][f"{self.modality}_aligned"] = corrected_embeddings

        return batch

    def fit(self, train_dataset):
        """
        Fit the FastMNN transform using training data.
        
        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            Training data.
            
        Returns
        -------
        FastMNNAlignmentTransform
            Self with fitted data.
        """
        # Use parent class fit method to prepare adata
        super().fit(train_dataset)
        logger.info("FastMNN transform fitted successfully")
        return self

