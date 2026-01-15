"""Transformation pipeline."""

from typing import Callable, Sequence

import numpy as np
from st_benchmark.core import Dataset, MultiDataset, MultiDatasetSplit, BaseTransform
from st_benchmark.core.data.lazylist import LazyList


class TransformPipelineNoVal(BaseTransform):
    """Class representing a pipeline of data transformations.

    Parameters
    ----------
    preprocessing: Callable[..., BaseTransform]
        Class for the preprocessing transform
    alignment: Callable[..., BaseTransform]
        Class for the alignment transform
    preprocessing_kwargs: Dict
        Kwargs for the preprocessing class constructor
    alignment_kwargs: Dict
        Kwargs for the alignment class constructor
    unique_preprocessing: bool
        Whether to fit the preprocessing transform on the whole dataset or on each
        individual fold, by default True
    modality: str
        The modality to process (e.g. 'rnaseq', 'visium'), by default 'visium'
    """

    def __init__(
        self,
        preprocessing: Callable[..., BaseTransform],
        alignment: Callable[..., BaseTransform],
        prediction: Callable[..., BaseTransform],
        preprocessing_kwargs: dict,
        alignment_kwargs: dict,
        prediction_kwargs: dict,
        unique_preprocessing: bool = True,
        do_prediction: bool = False,
        do_preprocessing: bool = False,
        add_pathways: bool = False,
        modality: str = "visium",
    ) -> None:
        super().__init__()

        if not do_preprocessing:
            preprocessing_kwargs.update({"max_genes": -1, "scaling_method": "identity"})

        self.preprocessing_transform = preprocessing(**preprocessing_kwargs)
        self.alignment_transform = alignment(**alignment_kwargs)
        self.modality = modality

        self.transformations = {
            "preprocessing": self.preprocessing_transform,
            "alignment": self.alignment_transform,
        }

        if do_prediction:
            self.prediction_transform = prediction(**prediction_kwargs)
            self.transformations["prediction"] = self.prediction_transform

        self.unique_preprocessing = unique_preprocessing
        self.do_prediction = do_prediction

        self.add_pathways = add_pathways

    def fit(self, whole_dataset: MultiDatasetSplit):
        """Fit all transforms, one after the other."""
        tr_dataset = MultiDataset.get_subset(
            whole_dataset, indices=np.arange(len(whole_dataset))
        )

        # fit preprocessing
        if self.unique_preprocessing:
            self.preprocessing_transform.fit(whole_dataset.base_dataset)
        else:
            self.preprocessing_transform.fit(tr_dataset)

        tr_dataset.set_transform(self.preprocessing_transform)
        tr_dataset._ds_features[self.modality] = Dataset(
            tr_dataset.get_x(
                self.modality,
                True
                if tr_dataset.features_datasets[self.modality].is_dataframe
                else False,
            )
        )
        tr_dataset.set_transform(None)

        if self.add_pathways:
            self.alignment_transform.fit(
                tr_dataset, self.preprocessing_transform._genes_info
            )
        # fit alignment module, no need to feedforward
        else:
            self.alignment_transform.fit(tr_dataset)
        self.transformations = {
            "preprocessing": self.preprocessing_transform,
            "alignment": self.alignment_transform,
        }

        if self.do_prediction:
            tr_dataset.set_transform(self.alignment_transform)
            tr_dataset._ds_features[f"{self.modality}_aligned"] = Dataset(
                tr_dataset.get_x(f"{self.modality}_aligned", True)
            )
            tr_dataset.set_transform(None)

            self.prediction_transform.fit(tr_dataset)
            self.transformations["prediction"] = self.prediction_transform

        return self

    def transform(self, batch):
        """Apply all transforms to the batch, one after the other."""
        for _, transform in self.transformations.items():
            batch = transform.transform(batch)
        return batch


def train_pipeline_transforms(
    train_datasets: Sequence[MultiDatasetSplit],
    other_datasets: dict[str, MultiDatasetSplit] | None = None,
    **kwargs,
) -> LazyList:
    """Train instances of :class:`TransformPipeline` transforms."""
    del other_datasets
    return LazyList(lambda ii: TransformPipelineNoVal(**kwargs).fit(train_datasets[ii]))
