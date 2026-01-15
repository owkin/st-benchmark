"""PCA transformation."""

from typing import Sequence

from st_benchmark.core import types
from st_benchmark.core import MultiDataset, MultiDatasetSplit
from st_benchmark.core import BaseTransform
from sklearn.decomposition import PCA


class PCATransform(BaseTransform):
    """Principal Component Analysis transform."""

    def __init__(
        self,
        n_components: int | float = 10,
        modality: str = "rnaseq",
    ):
        if isinstance(n_components, float):
            n_components = int(n_components)
        self.n_components = n_components
        self.pca = PCA(n_components=self.n_components)
        self.modality = modality

        # to check if there are losses for the plots
        self.do_plot_losses = False

    def fit(self, train_dataset: MultiDatasetSplit):  # pylint: disable=unused-argument
        """Fit PCA."""
        self.pca.fit(train_dataset.get_x(self.modality, True))
        return self

    def transform(self, batch: types.Batch):
        """Perform PCA transform."""
        if self.modality in batch["features"]:
            x = batch["features"][self.modality]
            x = self.pca.transform(x)
            batch["features"][f"{self.modality}_aligned"] = x
        return batch


def train_pca_transforms(
    train_datasets: Sequence[MultiDatasetSplit],
    other_datasets: (dict[str, MultiDataset] | None) = None,
    modality: str = "rnaseq",
    **kwargs,
) -> Sequence[PCATransform]:
    """Return PCA transformation."""
    del other_datasets, kwargs
    n_folds = len(train_datasets)
    transforms = [
        PCATransform(modality=modality).fit(train_datasets[ii]) for ii in range(n_folds)
    ]
    return transforms
