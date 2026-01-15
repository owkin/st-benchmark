import numpy as np
import pandas as pd
import scvi
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField
from scvi.dataloaders import AnnDataLoader

from st_benchmark.models.base_methods._keys import REGISTRY_KEYS
from st_benchmark.models.sysvi import SysVI
from st_benchmark.transforms.adata_transform import AdataTransform


class SysVIAlignmentTransform(AdataTransform):
    """
    SysVI alignment transform for cross-system integration.
    
    This transform uses SysVI (System-aware Variational Inference) to integrate
    data from different biological systems (e.g., mouse vs human) while preserving
    biological variation and correcting for system-specific batch effects.
    
    Parameters
    ----------
    batch_key : str
        Key for batch information in obs.
    label_key : str
        Key for cell type labels in obs.
    system_key : str
        Key for system information (e.g., "system" for mouse/human).
    modality : str, default="visium"
        Modality of the data.
    device : str, default="cuda"
        Device to use for training.
    max_epochs : int, default=200
        Maximum number of training epochs.
    embed_categorical_covariates : bool, default=True
        Whether to embed categorical covariates.
    z_distance_cycle_weight : float, default=5.0
        Weight for cycle-consistency loss.
    model_kwargs : dict, optional
        Additional keyword arguments for the SysVI model.
    num_workers : int, default=31
        Number of workers for data loading.
    """

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        system_key: str = "system",
        modality: str = "visium",
        device="cuda",
        max_epochs=200,
        embed_categorical_covariates=True,
        z_distance_cycle_weight=5.0,
        model_kwargs=None,
        num_workers: int = 31,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.DATA_BATCH_KEY = batch_key
        self.DATA_LABEL_KEY = label_key
        self.DATA_SYSTEM_KEY = system_key
        self.label_key = label_key
        self.modality = modality
        self.device = device
        self.max_epochs = max_epochs
        self.embed_categorical_covariates = embed_categorical_covariates
        self.z_distance_cycle_weight = z_distance_cycle_weight
        self.model_kwargs = model_kwargs or {}
        self.num_workers = num_workers
        self.model = None
        self.do_plot_losses = True
        self.original_cols = None
        self.train_adata = None
        self.train_indices = None
        self.is_fitted = False
        self.adata = None

    def fit(self, train_dataset: MultiDatasetSplit):
        """
        Fit the SysVI model.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset.

        Returns
        -------
        self : SysVIAlignmentTransform
            The fitted SysVIAlignmentTransform object.
        """
        super().fit(train_dataset)
        logger.info("Setting up SysVI model and saving training AnnData...")
        self.train_adata = self.adata.copy()

        # Validate batch key
        if self.DATA_BATCH_KEY not in self.train_adata.obs.columns:
            raise ValueError(f"Batch key '{self.DATA_BATCH_KEY}' not found in obs columns: {list(self.train_adata.obs.columns)}")

        # Ensure batch key is categorical
        if not pd.api.types.is_categorical_dtype(self.train_adata.obs[self.DATA_BATCH_KEY]):
            self.train_adata.obs[self.DATA_BATCH_KEY] = self.train_adata.obs[self.DATA_BATCH_KEY].astype('category')

        # Ensure cell_type column exists
        if "cell_type" not in self.train_adata.obs.columns:
            if "dominantcelltype" in self.train_adata.obs.columns:
                self.train_adata.obs.rename(
                    columns={"dominantcelltype": "cell_type"}, inplace=True
                )
            # Use label_key if available
            elif self.DATA_LABEL_KEY in self.train_adata.obs.columns:
                self.train_adata.obs["cell_type"] = self.train_adata.obs[self.DATA_LABEL_KEY]
            else:
                logger.warning("No cell type information found in obs")

        # Setup AnnDataManager for SysVI
        anndata_fields = [
            LayerField(registry_key=REGISTRY_KEYS.X_KEY, layer=None, is_count_data=True),
            CategoricalObsField(registry_key=REGISTRY_KEYS.BATCH_KEY, attr_key=self.DATA_BATCH_KEY),
        ]

        # Add system field if it exists
        if self.DATA_SYSTEM_KEY in self.train_adata.obs.columns:
            anndata_fields.append(
                CategoricalObsField(registry_key="system", attr_key=self.DATA_SYSTEM_KEY)
            )

        self.adata_manager = AnnDataManager(fields=anndata_fields)
        self.adata_manager.register_fields(self.train_adata)
        self.train_indices = np.arange(self.train_adata.n_obs)

        # Setup AnnData for SysVI
        # Ensure system information is properly encoded
        if self.DATA_SYSTEM_KEY in self.train_adata.obs.columns:
            # Convert system to categorical if needed
            if not pd.api.types.is_categorical_dtype(self.train_adata.obs[self.DATA_SYSTEM_KEY]):
                self.train_adata.obs[self.DATA_SYSTEM_KEY] = self.train_adata.obs[self.DATA_SYSTEM_KEY].astype('category')

            scvi.external.SysVI.setup_anndata(
                self.train_adata,
                batch_key=self.DATA_BATCH_KEY,
                categorical_covariate_keys=[self.DATA_SYSTEM_KEY]
            )
        else:
            # Fallback to standard setup without system information
            scvi.external.SysVI.setup_anndata(
                self.train_adata,
                batch_key=self.DATA_BATCH_KEY
            )

        # Create and train the model
        logger.info("Creating SysVI model...")

        # Check dataset size and adjust prior settings accordingly
        if self.train_adata.n_obs < 1000:
            logger.info(f"Small dataset detected ({self.train_adata.n_obs} observations), using standard_normal prior")
            # Convert ConfigDict to regular dict and modify
            model_kwargs_adjusted = dict(self.model_kwargs)
            # Remove VampPrior-specific parameters
            if 'n_prior_components' in model_kwargs_adjusted:
                del model_kwargs_adjusted['n_prior_components']
            prior = 'standard_normal'
        else:
            model_kwargs_adjusted = dict(self.model_kwargs)
            prior = self.model_kwargs.get('prior_distribution', 'vamp')

        self.model = SysVI(
            self.train_adata,
            device=self.device,
            embed_categorical_covariates=self.embed_categorical_covariates,
            prior=prior,
            **model_kwargs_adjusted
        )
        logger.info(f"SysVI model created successfully with {model_kwargs_adjusted.get('prior_distribution', 'vamp')} prior")

        # Train with cycle-consistency loss
        self.model.train(
            max_epochs=self.max_epochs,
            plan_kwargs={"z_distance_cycle_weight": self.z_distance_cycle_weight}
        )

        self.is_fitted = True
        return self

    def transform(self, batch: types.Batch):
        """
        Transform the batch using the fitted SysVI model.

        Parameters
        ----------
        batch : types.Batch
            The batch to transform.

        Returns
        -------
        types.Batch
            The transformed batch with latent representations
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before transformation")

        adata_val = super().transform(batch)

        # Ensure cell_type column exists
        if "cell_type" not in adata_val.obs.columns:
            if "dominantcelltype" in adata_val.obs.columns:
                adata_val.obs.rename(
                    columns={"dominantcelltype": "cell_type"}, inplace=True
                )
            # Use label_key if available
            elif self.DATA_LABEL_KEY in adata_val.obs.columns:
                adata_val.obs["cell_type"] = adata_val.obs[self.DATA_LABEL_KEY]

        # Setup AnnData for validation data with extend_categories=True
        # to handle new categories not seen during training
        # First, ensure validation data has the same setup as training data
        if self.DATA_SYSTEM_KEY in adata_val.obs.columns:
            scvi.external.SysVI.setup_anndata(
                adata_val,
                batch_key=self.DATA_BATCH_KEY,
                categorical_covariate_keys=[self.DATA_SYSTEM_KEY]
            )
        else:
            scvi.external.SysVI.setup_anndata(
                adata_val,
                batch_key=self.DATA_BATCH_KEY
            )

        batch_adata_manager = self.adata_manager.transfer_fields(
            adata_target=adata_val,
            extend_categories=True,
        )
        # Create dataloader with the properly setup adata from batch_adata_manager
        batch_size = batch["features"][self.modality].shape[0]
        effective_batch_size = min(batch_size, 50)
        batch_adl = AnnDataLoader(
            batch_adata_manager,
            shuffle=False,
            batch_size=effective_batch_size,
            num_workers=0
        )

        # Get latent representation using dataloader to avoid re-validation
        latent = self.model.get_latent(batch_adl)
        adata_val.obsm["X_sysvi"] = latent
        batch["features"][f"{self.modality}_aligned"] = latent

        # Clean up temporary objects to free memory
        del batch_adl
        del batch_adata_manager

        return batch
