"""Wrapper class for the STAGATE model."""

import gc
import random

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from anndata import AnnData
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.models.stagate import STAGATE
from st_benchmark.transforms.adata_transform import AdataTransform


class STAGATEAlignmentTransform(AdataTransform):
    """Wrapper class for the STAGATE model."""

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        device: str = "cuda",
        n_epochs: int = 1000,
        hidden_dims: list = [512, 30],
        random_seed: int = 0,
        modality: str = "visium",
        k_cutoff: int = 10,
        spatial_model: str = "KNN",
    ):
        super().__init__(modality=modality)
        self.DATA_BATCH_KEY = batch_key
        self.DATA_LABEL_KEY = label_key
        self.device = device
        self.n_epochs = n_epochs
        self.hidden_dims = hidden_dims
        self.random_seed = random_seed
        self.k_cutoff = k_cutoff
        self.spatial_model = spatial_model
        self.do_plot_losses = True
        self.model = None

    def preprocess_adata(self, adata: AnnData):
        """Preprocess the AnnData object for STAGATE."""
        adata_samples = []
        sample_ids = adata.obs[self.DATA_BATCH_KEY].unique()
        for sample_id in sample_ids:
            adata_sample = adata[adata.obs[self.DATA_BATCH_KEY] == sample_id]
            if "Spatial_Net" not in adata_sample.uns:
                STAGATE.cal_spatial_net(
                    adata_sample, k_cutoff=self.k_cutoff, model=self.spatial_model
                )
            adata_samples.append(adata_sample)
        adata_concat = sc.concat(adata_samples)
        adata_concat.uns["Spatial_Net"] = pd.concat([adata_sample.uns['Spatial_Net'] for adata_sample in adata_samples])
        adata_pyg = STAGATE.to_pyg_data(adata_concat)

        # clean up
        del adata_samples
        del adata
        del adata_concat
        gc.collect()

        return adata_pyg

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the STAGATE model according to the given training data X."""
        super().fit(train_dataset)
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

        # Ensure spatial coordinates are present
        if (
            hasattr(self, "modality")
            and hasattr(self, "adata")
            and "spatial" in train_dataset.features_dataframes
        ):
            spatial = train_dataset.features_dataframes["spatial"]
            if hasattr(self.adata, "obs") and not spatial.index.equals(
                self.adata.obs.index
            ):
                spatial = spatial.loc[self.adata.obs.index]
            self.adata.obsm["spatial"] = spatial.values

        data = self.preprocess_adata(self.adata)

        logger.info("Fitting STAGATE model...")
        data = data.to(self.device)
        input_dim = data.x.shape[1]
        self.model = STAGATE(
            input_dim,
            self.hidden_dims,
            device=self.device,
            random_seed=self.random_seed,
        )
        self.model.train(
            data.x,
            data.edge_index,
            n_epochs=self.n_epochs,
            lr=0.001,
            weight_decay=0.0001,
            gradient_clipping=5.0,
        )
        z = self.model.forward(data.x, data.edge_index)
        self.adata.obsm["STAGATE"] = z.to("cpu").detach().numpy()
        return self

    def transform(self, batch: types.Batch):
        """Return the STAGATE embedding for the batch using the trained self.model."""
        adata = super().transform(batch)
        if "spatial" in batch["features"]:
            adata.obsm["spatial"] = batch["features"]["spatial"]
        if "spatial" not in adata.obsm:
            raise ValueError(
                "Spatial coordinates are required for STAGATE but were not found in the batch or AnnData."
            )
        data = self.preprocess_adata(adata)
        data = data.to(self.device)
        z = self.model.forward(data.x, data.edge_index)
        emb = z.to("cpu").detach().numpy()
        batch["features"][f"{self.modality}_aligned"] = emb
        return batch
