"""Base class for data transforms."""

import pathlib
from typing import Dict, Optional, Sequence, Union

import dill
from ml_collections import config_dict

from st_benchmark.core.data import types
from st_benchmark.core.data.multidataset import MultiDataset, MultiDatasetSplit


class BaseTransform:
    """Base transform class.

    Defines batch transformations.

    The :code:`transform` method may include feature names into the transformed batch
    by setting :code:`batch["feature_names"]`. This can be useful in certain situations:
    for instance, when we perform feature selection and would like to inspect the names of
    the selected features (e.g., names of genes that were kept).
    """

    def transform(self, batch: types.Batch):
        return batch

    def save(self, filename: Union[pathlib.Path, str]) -> pathlib.Path:
        filename = pathlib.Path(filename).with_suffix(".pickle")
        filename.parent.mkdir(parents=True, exist_ok=True)
        with filename.open("wb") as ff:
            dill.dump(self, ff)
        return filename

    @classmethod
    def load(
        cls,
        filename: Union[pathlib.Path, str],
        config: Optional[config_dict.ConfigDict] = None,
    ):
        del cls, config
        filename = pathlib.Path(filename).with_suffix(".pickle")
        with filename.open("rb") as ff:
            obj = dill.load(ff)
        return obj


def train_transforms(
    train_datasets: Sequence[MultiDatasetSplit],
    other_datasets: Optional[Dict[str, MultiDataset]] = None,
    **kwargs,
) -> Sequence[BaseTransform]:
    """Template of a function to train representations.

    Parameters
    ----------
    train_datasets: Sequence[MultiDatasetSplit]
        List of training datasets. Same as training datasets sent to the trainer.
    other_datasets: Optional[Dict[str, MultiDataset]]
        List of auxiliary datasets that can be used to train a representation,
        but are not used by the trainer that comes after.
    **kwargs: dict
        Train transform functions can also take other parameters.
        You can define them by using :code:`functools.partial` when
        creating a configuration :attr:`meow_config.core.TransformConfig.train_transform_fn`.

    Returns
    -------
    transforms: Sequence[BaseTransform]
        A sequence of :class:`BaseTransform` instances, containing the transformation to be applied
        in each fold. Must have the same lenght as :code:`train_datasets`.
    """
    del other_datasets, kwargs
    n_folds = len(train_datasets)
    transforms = [BaseTransform() for _ in range(n_folds)]
    return transforms
