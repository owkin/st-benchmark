import numpy as np
import scvi
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField
from scvi.dataloaders import AnnDataLoader

from st_benchmark.models.base_methods._keys import REGISTRY_KEYS
from st_benchmark.models.scvi import SCVI
from st_benchmark.transforms.adata_transform import AdataTransform


class SCVIAlignmentTransform(AdataTransform):
    def __init__(
        self,
        batch_key: str,
        label_key: str,
        modality: str = "visium",
        device="cuda",
        max_epochs=10,
        model_kwargs=None,
        num_workers: int = 31,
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
        self.model = None
        self.do_plot_losses = True
        self.original_cols = None
        self.train_adata = None
        self.train_indices = None
        self.is_fitted = False
        self.adata = None


    def fit(self, train_dataset: MultiDatasetSplit):
        """
        Fit the SCVI model.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset.

        Returns
        -------
        self : SCVIAlignmentTransform
            The fitted SCVIAlignmentTransform object.
        """
        super().fit(train_dataset)
        logger.info("Setting up scVI model and saving training AnnData...")
        self.train_adata = self.adata.copy()
        if "cell_type" not in self.train_adata.obs.columns:
            self.train_adata.obs.rename(
                columns={"dominantcelltype": "cell_type"}, inplace=True
            )
        # Setup AnnDataManager for scVI
        anndata_fields = [
            LayerField(registry_key=REGISTRY_KEYS.X_KEY, layer=None, is_count_data=True),
            CategoricalObsField(registry_key=REGISTRY_KEYS.BATCH_KEY, attr_key=self.DATA_BATCH_KEY),
        ]
        self.adata_manager = AnnDataManager(fields=anndata_fields)
        self.adata_manager.register_fields(self.adata)
        self.train_indices = np.arange(self.train_adata.n_obs)

        # Setup AnnData for scVI
        scvi.model.SCVI.setup_anndata(
            self.train_adata,
            batch_key=self.DATA_BATCH_KEY
        )

        # Create and train the model
        self.model = SCVI(self.train_adata, device=self.device, **self.model_kwargs)
        self.model.train(max_epochs=self.max_epochs)

        self.is_fitted = True
        return self

    def transform(self, batch: types.Batch):
        """
        Transform the batch using the fitted SCVI model.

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
        if "cell_type" not in adata_val.obs.columns:
            adata_val.obs.rename(
                columns={"dominantcelltype": "cell_type"}, inplace=True
            )

        # Setup AnnData for validation data with extend_categories=True
        # to handle new categories not seen during training
        batch_adata_manager = self.adata_manager.transfer_fields(
            adata_target=adata_val,
            extend_categories=True,
        )
        batch_size = batch["features"]["visium"].shape[0]
        batch_adl = AnnDataLoader(batch_adata_manager, shuffle=False, batch_size=batch_size)
        # Get latent representation for validation data
        latent = self.model.get_latent(batch_adl)
        adata_val.obsm["X_scvi"] = latent
        batch["features"][f"{self.modality}_aligned"] = latent
        return batch
