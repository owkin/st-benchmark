import numpy as np
import pandas as pd
import scvi
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField, ObsmField
from scvi.dataloaders import AnnDataLoader
from sklearn.neighbors import NearestNeighbors

from st_benchmark.models.base_methods._keys import REGISTRY_KEYS
from st_benchmark.models.scviva import scVIVA
from st_benchmark.transforms.adata_transform import AdataTransform


class SCVIVAAlignmentTransform(AdataTransform):
    def __init__(
        self,
        batch_key: str,
        label_key: str,
        modality: str = "visium",
        device="cuda",
        max_epochs=10,
        model_kwargs=None,
        num_workers: int = 31,
        k_nn: int = 6, # k-nearest neighbors for niche composition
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
        self.k_nn = k_nn
        self.model = None
        self.do_plot_losses = True
        self.train_adata = None
        self.is_fitted = False
        self.adata_manager = None
        self.deconv_columns = None
        self.scvi_model = None

    def compute_niche_composition(
        self,
        deconvolution_fractions: pd.DataFrame,
        spatial_coords: np.ndarray,
        batch_info: np.ndarray,
    ) -> pd.DataFrame:
        """
        Compute niche composition by averaging deconvolution fractions over spatial neighbors.
        
        Parameters
        ----------
        deconvolution_fractions : pd.DataFrame
            DataFrame containing deconvolution fractions for each spot
        spatial_coords : np.ndarray
            Spatial coordinates of the spots
        batch_info : np.ndarray
            Batch information for each spot
            
        Returns
        -------
        pd.DataFrame
            DataFrame containing averaged deconvolution fractions (niche composition)
        """
        logger.info(f"Computing niche composition using k_nn={self.k_nn}")

        # Initialize the result dataframe with the same structure as deconvolution_fractions
        niche_composition = pd.DataFrame(
            index=deconvolution_fractions.index,
            columns=deconvolution_fractions.columns,
            dtype=float
        )

        # Process each batch separately to avoid mixing spots from different batches
        unique_batches = np.unique(batch_info)

        for batch in unique_batches:
            # Get indices for this batch
            batch_mask = batch_info == batch
            batch_indices = np.where(batch_mask)[0]

            if len(batch_indices) < self.k_nn:
                logger.warning(f"Batch {batch} has only {len(batch_indices)} spots, using all for averaging")
                k_nn_batch = len(batch_indices)
            else:
                k_nn_batch = self.k_nn

            # Get spatial coordinates for this batch
            batch_spatial = spatial_coords[batch_mask]

            # Compute k-NN for this batch
            nbrs = NearestNeighbors(n_neighbors=k_nn_batch, algorithm='auto').fit(batch_spatial)
            distances, indices = nbrs.kneighbors(batch_spatial)

            # Average deconvolution fractions over neighbors for each spot in this batch
            for i, global_idx in enumerate(batch_indices):
                # Get neighbor indices (indices are relative to batch, so we need to map back to global)
                neighbor_local_indices = indices[i]
                neighbor_global_indices = batch_indices[neighbor_local_indices]

                # Average deconvolution fractions over neighbors
                neighbor_fractions = deconvolution_fractions.iloc[neighbor_global_indices]
                niche_composition.iloc[global_idx] = neighbor_fractions.mean(axis=0)

        logger.info(f"Computed niche composition for {len(niche_composition)} spots")
        return niche_composition

    def fit(self, train_dataset: MultiDatasetSplit):
        """
        Fit the SCVIVA model.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            The training dataset.

        Returns
        -------
        self : SCVIVAAlignmentTransform
            The fitted SCVIVAAlignmentTransform object.
        """
        super().fit(train_dataset)
        logger.info("Setting up scVIVA model and saving training AnnData...")
        self.train_adata = self.adata.copy()
        if "cell_type" not in self.train_adata.obs.columns:
            self.train_adata.obs.rename(
                columns={self.DATA_LABEL_KEY: "cell_type"}, inplace=True
            )
        if "batch" not in self.train_adata.obs.columns:
            self.train_adata.obs.rename(
                columns={self.DATA_BATCH_KEY: "batch"}, inplace=True
            )
        deconv = train_dataset.features_dataframes["deconvolution_fractions"]
        self.deconv_columns = deconv.columns
        spatial = train_dataset.get_x("spatial")
        self.train_adata.obsm["spatial"] = spatial

        # Compute niche composition using spatial neighbors
        batch_info = self.train_adata.obs["batch"].values
        niche_composition = self.compute_niche_composition(
            deconvolution_fractions=deconv,
            spatial_coords=spatial,
            batch_info=batch_info,
        )
        self.train_adata.obsm["niche_composition"] = niche_composition

        # Get expression embedding using SCVI
        logger.info("Getting training expression embedding using SCVI")
        self.train_adata.obsm["X_scVI"] = self.get_embedding(self.train_adata)

        # Ensure cell_type has proper categorical format for scvi
        # (scvi expects categories as array, not pandas Index)
        if "cell_type" in self.train_adata.obs.columns:
            cell_type_values = self.train_adata.obs["cell_type"].astype(str).values
            self.train_adata.obs["cell_type"] = pd.Categorical(cell_type_values)

        # SCVIVA preprocessing and setup
        # use smaller kNN because spots are far apart in Visium
        scvi.external.SCVIVA.preprocessing_anndata(
            self.train_adata, k_nn=self.k_nn, sample_key="batch"
        )
        scvi.external.SCVIVA.setup_anndata(self.train_adata, batch_key="batch")


        # Setup AnnDataManager for scVIVA
        anndata_fields = [
            LayerField(registry_key=REGISTRY_KEYS.X_KEY, layer=None, is_count_data=True),
            CategoricalObsField(registry_key='batch', attr_key='batch'),
            CategoricalObsField(registry_key='_scvi_batch', attr_key='_scvi_batch'),
            CategoricalObsField(registry_key='_scvi_labels', attr_key='_scvi_labels'),
            ObsmField(registry_key="niche_composition", attr_key="niche_composition"),
            ObsmField(registry_key="spatial", attr_key="spatial"),
            ObsmField(registry_key="X_scVI", attr_key="X_scVI"),
            ObsmField(registry_key="niche_indexes", attr_key="niche_indexes"),
            ObsmField(registry_key="niche_activation", attr_key="niche_activation"),
            ObsmField(registry_key="niche_distances", attr_key="niche_distances"),
        ]
        self.adata_manager = AnnDataManager(fields=anndata_fields)
        self.adata_manager.register_fields(self.train_adata)


        # Create and train the model
        self.model = scVIVA(self.train_adata, device=self.device, **self.model_kwargs)
        logger.info("Training scVIVA model")
        self.model.train(max_epochs=self.max_epochs)

        self.is_fitted = True
        return self

    def transform(self, batch: types.Batch):
        """
        Transform the batch using the fitted SCVIVA model.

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
                columns={self.DATA_LABEL_KEY: "cell_type"}, inplace=True
            )
        if "batch" not in adata_val.obs.columns:
            adata_val.obs.rename(
                columns={self.DATA_BATCH_KEY: "batch"}, inplace=True
            )

        # Add required data modalities for validation data
        if "spatial" not in adata_val.obsm.keys():
            adata_val.obsm["spatial"] = batch["features"]["spatial"]

        # Compute niche composition for validation data
        if "niche_composition" not in adata_val.obsm.keys():
            deconv_val = pd.DataFrame(
                batch["features"]["deconvolution_fractions"],
                columns=self.deconv_columns,
                index=adata_val.obs_names,  # Set index to match AnnData obs_names
            )
            batch_info_val = adata_val.obs["batch"].values
            niche_composition_val = self.compute_niche_composition(
                deconvolution_fractions=deconv_val,
                spatial_coords=batch["features"]["spatial"],
                batch_info=batch_info_val,
            )
            adata_val.obsm["niche_composition"] = niche_composition_val

        # Get expression embedding for validation data
        logger.info("Getting scVI embedding for validation data")
        adata_val.obsm["X_scVI"] = self.get_embedding(adata_val)

        # Ensure cell_type has proper categorical format for scvi
        if "cell_type" in adata_val.obs.columns:
            cell_type_values = adata_val.obs["cell_type"].astype(str).values
            adata_val.obs["cell_type"] = pd.Categorical(cell_type_values)

        # Setup SCVIVA preprocessing for validation data
        scvi.external.SCVIVA.preprocessing_anndata(
            adata_val, k_nn=6, sample_key="batch"
        )
        scvi.external.SCVIVA.setup_anndata(adata_val, batch_key="batch")

        # Transfer AnnDataManager fields with extend_categories=True
        batch_adata_manager = self.adata_manager.transfer_fields(
            adata_target=adata_val,
            extend_categories=True,
        )
        batch_size = batch["features"]["visium"].shape[0]
        batch_adl = AnnDataLoader(batch_adata_manager, shuffle=False, batch_size=batch_size)

        # Get latent representation for validation data
        latent = self.model.model.get_latent_representation(dataloader=batch_adl)
        adata_val.obsm["X_scviva"] = latent
        batch["features"][f"{self.modality}_aligned"] = latent
        return batch

    def get_embedding(self, adata):
        """
        Get the embedding of the data using SCVI.
        """
        if self.scvi_model is None:
            scvi.model.SCVI.setup_anndata(adata)
            self.scvi_model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood="nb")
            self.scvi_model.train()
        return self.scvi_model.get_latent_representation(adata)
