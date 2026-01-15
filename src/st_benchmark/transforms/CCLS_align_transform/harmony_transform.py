"""Harmony transform."""

from typing import Dict, Sequence

import pandas as pd
from harmony import harmonize
from st_benchmark.core import types
from st_benchmark.core import MultiDataset, MultiDatasetSplit
from st_benchmark.core import BaseTransform
from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA

from st_benchmark.transforms.CCLS_align_transform.pca_transform import PCATransform


class HarmonyTransform(BaseTransform):
    """Harmony transform."""

    def __init__(
        self,
        embedding: str | TransformerMixin = PCA,
        embedding_kwargs: dict | None = None,
        harmonize_kwargs: dict | None = None,
        modality: str = "rnaseq",
        DATA_BATCH_KEY: str = "sample_id",
        DATA_LABEL_KEY: str = "celltype",
    ):
        if embedding_kwargs is None:
            embedding_kwargs = {}
        if harmonize_kwargs is None:
            harmonize_kwargs = {}
        if isinstance(embedding, str):
            if embedding.lower() == "pca":
                embedding = PCA
            else:
                raise ValueError(f"embedding {embedding} not supported")
        self.embedding = embedding(**embedding_kwargs)
        self.harmonize_kwargs = harmonize_kwargs
        self.modality = modality
        self.DATA_BATCH_KEY = DATA_BATCH_KEY
        self.DATA_LABEL_KEY = DATA_LABEL_KEY

        self.origin_col_id = None
        self.primary_site_col_id = None

        # to check if there are losses for the plots
        self.do_plot_losses = False

    def fit(self, train_dataset: MultiDatasetSplit):  # pylint: disable=unused-argument
        """Fit embedding."""
        self.embedding.fit(train_dataset.get_x(self.modality, True))
        self.origin_col_id = (
            train_dataset.features_dataframes["metadata"].columns.values
            == self.DATA_BATCH_KEY
        ).argmax()
        self.primary_site_col_id = (
            train_dataset.features_dataframes["metadata"].columns.values
            == self.DATA_LABEL_KEY
        ).argmax()
        return self

    def transform(self, batch: types.Batch):
        """Harmonize."""
        if self.modality in batch["features"]:
            x = batch["features"][self.modality]
            x = self.embedding.transform(x)
            origin = batch["features"]["metadata"][:, self.origin_col_id]
            primary_site = batch["features"]["metadata"][:, self.primary_site_col_id]
            obs = pd.DataFrame(
                {self.DATA_BATCH_KEY: origin, self.DATA_LABEL_KEY: primary_site}
            )

            z = harmonize(
                x, obs, batch_key=self.DATA_BATCH_KEY, **self.harmonize_kwargs
            )
            batch["features"][f"{self.modality}_aligned"] = z
        return batch


def train_harmony_transforms(
    train_datasets: Sequence[MultiDatasetSplit],
    other_datasets: Dict[str, MultiDataset] | None = None,
    modality: str = "rnaseq",
    **kwargs,
) -> Sequence[PCATransform]:
    """Return Harmony transformation."""
    del other_datasets, kwargs
    n_folds = len(train_datasets)
    transforms = [
        HarmonyTransform(modality=modality).fit(train_datasets[ii])
        for ii in range(n_folds)
    ]
    return transforms
