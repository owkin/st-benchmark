"""Wrapper class for the BBKNN model."""

import bbknn
import scanpy as sc
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.adata_transform import AdataTransform


class BBKNNAlignmentTransform(AdataTransform):
    """Wrapper class for the BBKNN batch correction method."""

    def __init__(
        self,
        batch_key: str = "batch",
        neighbors_within_batch: int = 3,
        n_pcs: int = 50,
        modality: str = "visium",
        **kwargs,
    ):
        super().__init__(modality=modality)
        self.batch_key = batch_key
        self.neighbors_within_batch = neighbors_within_batch
        self.n_pcs = n_pcs
        self.kwargs = kwargs

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the BBKNN model according to the given training data X."""
        super().fit(train_dataset)
        logger.info("Running BBKNN batch correction...")
        sc.tl.pca(self.adata, n_comps=self.n_pcs)
        bbknn.bbknn(
            self.adata,
            batch_key=self.batch_key,
            neighbors_within_batch=self.neighbors_within_batch,
            n_pcs=self.n_pcs,
            **self.kwargs,
        )
        # Optionally, store the embedding
        if "X_pca" in self.adata.obsm:
            self.adata.obsm["X_bbknn"] = self.adata.obsm["X_pca"]
        return self

    def transform(self, batch: types.Batch):
        """Return the BBKNN embedding for the batch."""
        adata = super().transform(batch)
        if "X_bbknn" not in adata.obsm:
            raise ValueError(
                "BBKNN embedding ('X_bbknn') not found in AnnData.obsm. Did you call fit()?"
            )
        emb = adata.obsm["X_bbknn"]
        batch["features"][f"{self.modality}_aligned"] = emb
        return batch
