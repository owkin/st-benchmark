"""Combat transform using neuroCombat with learned parameters for IID data."""

import numpy as np
import pandas as pd
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from neuroCombat import neuroCombat

from st_benchmark.transforms.adata_transform import AdataTransform


def combat_transform(query_data, query_covars, estimates, info, batch_col):
    """
    Apply ComBat adjustment to new data using precomputed estimates.
    
    Parameters
    ----------
    query_data : np.ndarray
        Query data to be corrected (features x samples)
    query_covars : pd.DataFrame
        Covariates for query data
    estimates : dict
        ComBat estimates from training
    info : dict
        ComBat info from training
    batch_col : str
        Name of batch column
        
    Returns
    -------
    np.ndarray
        Corrected query data
    """
    # Use the neuroCombatFromTraining function which is designed for this purpose
    from st_benchmark.models.neuroCombat import neuroCombatFromTraining

    # Get batch information
    batch = query_covars[batch_col].values

    # Apply ComBat correction using pre-trained estimates
    result = neuroCombatFromTraining(
        dat=query_data,
        batch=batch,
        estimates=estimates
    )

    return result['data']


class CombatIIDTransform(AdataTransform):
    """Combat transform using neuroCombat with learned parameters for IID data.
    
    This transform learns ComBat parameters during fit and applies them during transform.
    It only works for query data that belongs to batches seen during training.
    
    Parameters
    ----------
    batch_key : str
        Key for the batch column in the metadata.
    label_key : str
        Key for the label column in the metadata.
    modality : str
        The data modality to process (e.g. 'rnaseq', 'visium'), by default 'rnaseq'
    categorical_cols : list
        List of categorical column names in metadata, by default []
    continuous_cols : list
        List of continuous column names in metadata, by default []
    eb : bool
        Should Empirical Bayes be performed?, by default True
    parametric : bool
        Should parametric adjustments be performed?, by default True
    mean_only : bool
        Should only means be adjusted (no scaling)?, by default False
    ref_batch : str or None
        Batch name to use as reference, by default None
    """

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        modality: str = "rnaseq",
        categorical_cols: list = None,
        continuous_cols: list = None,
        eb: bool = True,
        parametric: bool = True,
        mean_only: bool = False,
        ref_batch: str = None,
    ):
        super().__init__()
        self.batch_key = batch_key
        self.label_key = label_key
        self.modality = modality
        self.categorical_cols = categorical_cols or []
        self.continuous_cols = continuous_cols or []
        self.eb = eb
        self.parametric = parametric
        self.mean_only = mean_only
        self.ref_batch = ref_batch
        self.do_plot_losses = False

        # Store learned parameters
        self.estimates = None
        self.info = None
        self.is_fitted = False

    def _init_models(self):
        """Init method - not needed for this transform."""
        pass

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the ComBat model and learn parameters.
        
        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            Training dataset containing the data to learn from.
            
        Returns
        -------
        self
            Fitted transform
        """
        # Get training data
        X = train_dataset.get_x(self.modality, True)  # Get as dense array
        metadata = train_dataset.features_dataframes["metadata"]

        # Prepare covariates for neuroCombat
        covars = metadata.copy()

        # Ensure batch column exists
        if self.batch_key not in covars.columns:
            raise ValueError(f"Batch key '{self.batch_key}' not found in metadata columns: {covars.columns.tolist()}")

        # Run neuroCombat to learn parameters
        # neuroCombat expects data in format (features × samples), so we need to transpose
        X_transposed = X.T  # Convert from (samples × features) to (features × samples)

        logger.info(f"Fitting ComBat with {X_transposed.shape[1]} samples and {X_transposed.shape[0]} features")
        logger.info(f"Batches: {covars[self.batch_key].unique()}")

        result = neuroCombat(
            dat=X_transposed,
            covars=covars,
            batch_col=self.batch_key,
            categorical_cols=self.categorical_cols,
            continuous_cols=self.continuous_cols,
            eb=self.eb,
            parametric=self.parametric,
            mean_only=self.mean_only,
            ref_batch=self.ref_batch
        )

        # Store learned parameters
        self.estimates = result['estimates']
        self.info = result['info']
        self.is_fitted = True

        # Clean up temporary dense arrays to free memory
        del X
        del X_transposed

        logger.info("ComBat parameters learned successfully")
        return self

    def transform(self, batch: types.Batch):
        """Apply learned ComBat parameters to new data.
        
        Parameters
        ----------
        batch : types.Batch
            Batch containing data to transform.
            
        Returns
        -------
        types.Batch
            Batch with corrected data
        """
        if not self.is_fitted:
            raise ValueError("Transform must be fitted before calling transform")

        # Get query data
        X = batch["features"][self.modality]
        metadata = batch["features"].get("metadata", None)

        if metadata is None:
            raise ValueError("'metadata' not found in batch['features'].")

        # Convert to dense if needed
        if hasattr(X, "toarray"):
            X_dense = X.toarray()
        else:
            X_dense = X

        # Create covariates DataFrame
        if isinstance(metadata, np.ndarray):
            # Convert numpy array to DataFrame
            if self.batch_key == "sample_id":
                batch_col_idx = 0
            else:
                raise ValueError(f"Batch key '{self.batch_key}' not supported for numpy metadata")

            query_covars = pd.DataFrame({
                self.batch_key: metadata[:, batch_col_idx]
            })
        else:
            query_covars = pd.DataFrame(metadata)

        # Check if all batches in query data were seen during training
        query_batches = set(query_covars[self.batch_key].unique())
        training_batches = set(self.info['batch_levels'])
        unseen_batches = query_batches - training_batches

        if unseen_batches:
            raise ValueError(
                f"Query data contains batches not seen during training: {unseen_batches}. "
                f"Training batches: {training_batches}"
            )

        # Apply ComBat correction
        # neuroCombat expects data in format (features × samples), so we need to transpose
        X_dense_transposed = X_dense.T  # Convert from (samples × features) to (features × samples)

        logger.info(f"Applying ComBat correction to {X_dense_transposed.shape[1]} samples")
        X_corrected_transposed = combat_transform(
            X_dense_transposed,
            query_covars,
            self.estimates,
            self.info,
            self.batch_key
        )

        # Transpose back to original format (samples × features)
        X_corrected = X_corrected_transposed.T

        # Store corrected data
        batch["features"][f"{self.modality}_aligned"] = X_corrected

        # Clean up temporary dense arrays to free memory
        del X_dense
        del X_dense_transposed
        del X_corrected_transposed

        return batch

