"""Classes defining multimodal (and possibly multitask) datasets."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas
import torch
import torch.utils.data
from loguru import logger
from scipy.sparse import csr_array, sparray

from st_benchmark.core.data.dataset import Dataset

if TYPE_CHECKING:
    from st_benchmark.core.base.base_transform import BaseTransform
    from st_benchmark.config.core import DataConfig


def _make_batch(dd):
    for key, val in dd["features"].items():
        dd["features"][key] = np.expand_dims(val, axis=0)
    if "labels" in dd:
        for key, val in dd["labels"].items():
            dd["labels"][key] = np.expand_dims(val, axis=0)
    return dd


def _unmake_batch(dd):
    for key, val in dd["features"].items():
        dd["features"][key] = val[0]
    if "labels" in dd:
        for key, val in dd["labels"].items():
            dd["labels"][key] = val[0]
    return dd


class MultiDataset(torch.utils.data.Dataset):
    """Class used to get items from possibly multi-modal and/or multi-task datasets.

    Provides tools for preloading data from disk.

    Parameters
    ----------
    features_dataframes: Dict[str, Union[pandas.DataFrame, csr_array, tuple[csr_array, Sequence[str]]]]
        Dictionary of dataframes or sparse csr matrices for features. Keys = modalities.
        If a tuple is provided, the first element is a csr matrix and the second element is its index
        for the Dataset creation.
        Features can be either arrays or paths to files to be loaded (e.g. paths to histology features), see
        load_feature_fns.
    labels_dataframes: Dict[str, pandas.DataFrame], optional
        Dictionary of dataframes for labels. Keys = tasks.
        If None, __getitem__ returns dummy labels.
    metadata_dataframe: pandas.DataFrame, optional
        Dataframe containing metadata. For instance, it may contain additional information required for
        stratification (e.g., center from which data were collected).
    load_feature_fns: Dict[str, Callable[[pandas.Series], np.ndarray]], optional
        Dictionary for loading features. Used if the feature is a path, and load_feature_fns[modality]
        loads the features from the corresponding file.
    index_mode: Union[str, int]
        If "sample_wise", __getitem__ accepts an integer i as input and
        returns the sample corresponding to the i-th row of the dataset.
        If integer equal to L, __getitem__ accepts an L-th level index as input and
        returns the concatenation of all the samples corresponding to that index.
        Default: "sample_wise".
    """

    def __init__(
        self,
        *,
        features_dataframes: Dict[str, Union[pandas.DataFrame, csr_array, dict[str, Union[csr_array, Sequence[str]]]]],
        labels_dataframes: Optional[Dict[str, pandas.DataFrame]] = None,
        metadata_dataframe: Optional[pandas.DataFrame] = None,
        load_feature_fns: Optional[Dict[str, Callable[[pandas.Series], np.ndarray]]] = None,
        preload_data: bool = False,
        index_mode: Union[str, int] = "sample_wise",
    ) -> None:
        super().__init__()
        self._metadata_dataframe = metadata_dataframe

        modalities = sorted(list(features_dataframes.keys()))
        if labels_dataframes is not None:
            tasks = sorted(list(labels_dataframes.keys()))
        else:
            tasks = None

        # create datasets for features
        self._ds_features = {}
        for modality in modalities:
            data_load_fn = None
            if load_feature_fns is not None and modality in load_feature_fns:
                data_load_fn = load_feature_fns[modality]
            if isinstance(features_dataframes[modality], dict):
                self._ds_features[modality] = Dataset(
                    data=features_dataframes[modality]["data"],
                    index=features_dataframes[modality].get("index", None),
                    columns=features_dataframes[modality].get("columns", None),
                    data_load_fn=data_load_fn,
                    preload_data=preload_data,
                    index_mode=index_mode,
                )
            else:
                self._ds_features[modality] = Dataset(
                    data=features_dataframes[modality],
                    data_load_fn=data_load_fn,
                    preload_data=preload_data,
                    index_mode=index_mode,
                )

        # create datasets for tasks (if any)
        if tasks is not None:
            self._ds_labels = {}
            for task in tasks:
                self._ds_labels[task] = Dataset(
                    data=labels_dataframes[task],
                    preload_data=False,
                    index_mode=index_mode,
                )
        else:
            self._ds_labels = None

        # check indices
        self._check_df_indices()

        # transform
        self._transform = None

    @property
    def metadata_dataframe(self):
        return self._metadata_dataframe

    @property
    def features_dataframes(self):
        dfs = {}
        for key in self.modalities:
            dset = self._ds_features[key]
            assert dset.is_dataframe or dset.is_csr_array
            dfs[key] = dset.data
        return dfs

    @property
    def labels_dataframes(self):
        if self._ds_labels is None:
            return None
        dfs = {}
        for key in self.tasks:
            dset = self._ds_labels[key]
            assert dset.is_dataframe
            dfs[key] = dset.data
        return dfs

    @property
    def index_mode(self) -> Union[str, int]:
        """Index mode."""
        return self._ds_features[self.modalities[0]].index_mode

    def set_index_mode(self, index_mode: Union[str, int]):
        """Set index mode."""
        for modality in self.modalities:
            self._ds_features[modality].set_index_mode(index_mode)
        if self.tasks is not None:
            for task in self.tasks:
                self._ds_labels[task].set_index_mode(index_mode)

    @property
    def features_datasets(self):
        """Dict[str, Dataset] with the datasets for the features."""
        return self._ds_features

    @property
    def labels_datasets(self):
        """Dict[str, Dataset] with the datasets for the labels."""
        return self._ds_labels

    @property
    def modalities(self):
        """List[str] with the modalities of the features in the dataset."""
        return sorted(list(self._ds_features.keys()))

    @property
    def tasks(self):
        """List[str] with the tasks/labels in the dataset."""
        if self._ds_labels:
            return sorted(list(self._ds_labels.keys()))
        return None

    @property
    def transform(self):
        return self._transform

    @property
    def indices(self):
        return self._ds_features[self.modalities[0]].indices

    @property
    def is_multiindex(self) -> bool:
        """Return True if the dataset is multi-indexed."""
        return self._ds_features[self.modalities[0]].is_multiindex

    def set_transform(self, transform: BaseTransform):
        """Define transform to be applied to data."""
        self._transform = transform

    def _check_df_indices(self):
        # Check that all dataframes (features and labels) have the same indices
        # at the 0-th level.
        all_datasets = []
        all_datasets.extend([self._ds_features[key] for key in self.modalities])
        if self.tasks is not None:
            all_datasets.extend([self._ds_labels[key] for key in self.tasks])
        prev_indices = all_datasets[0].get_index(level=0)
        for dset in all_datasets[1:]:
            current_indices = dset.get_index(level=0)
            assert np.all(current_indices == prev_indices), "Index mismatch between datasets."
            prev_indices = current_indices

    @classmethod
    def from_data_config(cls, config_data: DataConfig):
        """Create a MultiDataset instance from a data configuration.

        Parameters
        ----------
        config_data: DataConfig
            Data configuration.

        Raises
        ------
        RuntimeError
            If the object returned by config_data.dataset_constructor is not an instance of MultiDataset
        """
        if config_data.dataset_constructor is not None:
            logger.info("Building MultiDataset using config_data.dataset_constructor.")
            dset = config_data.dataset_constructor()
            if not isinstance(dset, cls):
                raise RuntimeError(
                    "The constructor defined in config_data.dataset_constructor "
                    "must return an instance of MultiDataset."
                )
            return dset
        #
        # Modalities and tasks to use
        #
        selected_modalities = config_data.enabled_modalities
        selected_tasks = config_data.enabled_tasks
        logger.info(f"Loading data. Selected modalities: {selected_modalities}, selected tasks: {selected_tasks}.\n")

        #
        # Load labels
        #
        labels_dataframes = {}
        for task in selected_tasks:
            logger.info(f"Loading {task} data...")
            labels_dataframes[task] = config_data.labels_loading[task]()

        #
        # Load features
        #
        features_dataframes = {}
        for modality in selected_modalities:
            logger.info(f"Loading {modality} data...")
            features_dataframes[modality] = config_data.modalities_loading[modality]()

        #
        # Load metadata
        #
        metadata_dataframe = None
        if config_data.metadata_loading is not None:
            logger.info("Loading metadata...")
            metadata_dataframe = config_data.metadata_loading()

        #
        # Align dataframes
        #
        if config_data.align_fn == "default":
            # Lazy import to avoid circular dependency
            from st_benchmark.core.preprocessing.align import align_dataframes
            align_fn = align_dataframes
        else:
            align_fn = config_data.align_fn

        if align_fn is not None:
            logger.info("Aligning dataframes...")
            features_dataframes, labels_dataframes = align_fn(
                features_dataframes=features_dataframes, labels_dataframes=labels_dataframes
            )

        #
        # Build full dataset
        #
        full_dataset = cls(
            features_dataframes=features_dataframes,
            labels_dataframes=labels_dataframes,
            metadata_dataframe=metadata_dataframe,
            load_feature_fns=config_data.load_feature_fns,
            preload_data=config_data.preload_features,
        )

        return full_dataset

    def __len__(self) -> int:
        return len(self._ds_features[self.modalities[0]])

    def __getitem__(self, index: Union[int, str]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        output = {
            "features": {},
            "labels": {},
            "df_index": None,
        }

        def _get_index_from_dset(dset: Dataset, index: Union[int, str]):
            if self.index_mode == "sample_wise":
                return dset.index[index]
            level = self.index_mode
            indices = np.where(dset.get_index(level) == index)[0]
            if len(indices) == 0:
                raise IndexError(f"Index {index} at level {level} not found in dataset.")
            if len(indices) == 1:
                return dset.index[indices[0]]
            return dset.index[indices]

        for modality in self.modalities:
            item = self._ds_features[modality][index]
            output["features"][modality] = item
            # output["df_index"] = self._ds_features[modality].index[index]
            output["df_index"] = _get_index_from_dset(self._ds_features[modality], index)

        if self.tasks is not None:
            for task in self.tasks:
                item = self._ds_labels[task][index]
                output["labels"][task] = item
                # output["df_index"] = self._ds_labels[task].index[index]
                output["df_index"] = _get_index_from_dset(self._ds_labels[task], index)

        else:
            output.update({"labels": {"none": np.zeros(1)}})

        # apply transform (if any)
        if self.transform is not None:
            output = _unmake_batch(self.transform.transform(_make_batch(output)))
        return output

    def get_dataframe_indices(self) -> np.ndarray:
        """Return dataframe indices."""
        return self._ds_features[self.modalities[0]].index

    def get_x(
        self, modality: str, return_df: bool = False
    ) -> Union[np.ndarray, csr_array, pandas.DataFrame, List[np.ndarray]]:
        """Return array (or list of arrays) containing features of a given modality.

        Warning: calling this method with preload all features using a for loop.

        Parameters
        ----------
        modality: str
            Modality for which to return the features.
        return_df: bool
            If True, returns a dataframe with named columns instead of a numpy array.

        Returns
        -------
        X: Union[np.ndarray, pandas.DataFrame, List[np.ndarray]]
            Array, dataframe, or list of arrays containing features.
        """
        if self.transform is None:
            x_out = self._ds_features[modality].get_array()
            if isinstance(x_out, pandas.DataFrame):
                feature_names = self.features_dataframes[modality].columns.values
            elif isinstance(x_out, sparray):
                feature_names = self._ds_features[modality].columns
            else:  # csr_array
                feature_names = None

        else:
            x_batch = {}
            for mod in self.modalities:
                x_batch[mod] = self._ds_features[mod].get_array()
            x_batch_transformed = self.transform.transform({"features": x_batch})
            x_out = x_batch_transformed["features"][modality]
            if "feature_names" not in x_batch_transformed or modality not in x_batch_transformed["feature_names"]:
                try:
                    feature_names = np.arange(x_out.shape[1])
                except Exception:
                    feature_names = None
            else:
                feature_names = x_batch_transformed["feature_names"][modality]

        if isinstance(x_out, sparray):
            x_out.index = self._ds_features[modality].index
            x_out.columns = np.array(feature_names)

        if return_df:
            if isinstance(x_out, pandas.DataFrame):
                return x_out
            return pandas.DataFrame(
                x_out if isinstance(x_out, np.ndarray) else x_out.toarray(),
                columns=feature_names,
                index=self.get_dataframe_indices(),
            )
        return x_out

    def get_y(self, task: str) -> np.ndarray:
        """Return array (or list of arrays) containing labels of a given task.

        Parameters
        ----------
        task: str
            Task for which to return the labels.
        """
        return self._ds_labels[task].get_array()

    def loc(self, df_index: Union[str, int], to_dict: bool = False) -> Dict[str, Union[np.ndarray, Dict[str, Any]]]:
        """Return modalities' values for a given patient's ID.

        Parameters
        ----------
        df_index: Union[str, int]
            Patient's ID
        to_dict: bool, default = False
            If True, returns for each modality a dictionary of type
            {
                'colname1': value1,
                'colname2': value2,
                ...,
                'item': `item`
            },
            where `item` is the integer index corresponding to `df_index` index in
            `dataset.features_dataframes[modality]` dataframe.

            If False, for each modality returns a numpy ndarray. Default to False.

        Returns
        -------
        output: dict
            If `to_dict` = True, returns a dictionary structured as
            {
                'modality1': {
                    'colname1': value1,
                    'colname2': value2,
                    ...,
                    'item':`item`
                },
                'modality2': {
                    'colname1': value1,
                    'colname2': value2,
                    ...,
                    'item': `item`
                },
                ...
            }

            else if `to_dict` = False, returns a dictionary structured as
            {
                'modality1': np.ndarray[value1, value2, ...],
                'modality2': np.ndarray[value1, value2, ...],
                ...
            }
        """
        output = {}
        for modality in self.modalities:
            _out = self.features_dataframes[modality].loc[df_index]
            if to_dict:
                item = self.features_dataframes[modality].index.get_loc(df_index)
                _out = _out.to_dict()
                _out.update({"item": item})
                output[modality] = _out
            else:
                output[modality] = np.array(_out)
        return output

    @classmethod
    def get_subset(cls, dataset: MultiDataset, indices: np.ndarray):
        subset = MultiDataset(features_dataframes={"none": pandas.DataFrame()})
        subset._metadata_dataframe = dataset._metadata_dataframe  # pylint: disable=protected-access
        subset._transform = dataset._transform  # pylint: disable=protected-access

        subset._ds_features = {}
        subset._ds_labels = None
        for modality in dataset.modalities:
            subset._ds_features[modality] = Dataset.get_subset(
                dataset._ds_features[modality], indices  # pylint: disable=protected-access
            )
        if dataset.tasks is not None:
            subset._ds_labels = {}
            for task in dataset.tasks:
                subset._ds_labels[task] = Dataset.get_subset(
                    dataset._ds_labels[task], indices  # pylint: disable=protected-access
                )
        return subset

    @classmethod
    def from_numpy(
        cls,
        features: np.ndarray,
        labels: Union[np.ndarray, None] = None,
        feature_name: str = "X",
        label_name: str = "y",
    ) -> MultiDataset:
        """Create a MultiDataset instance from numpy arrays.

        Parameters
        ----------
        features: np.ndarray
            Features array as numpy array, must be 2D.
        labels: Union[np.ndarray, None], optional
            Labels array as numpy array, must be 2D.
        feature_name: str, optional
            Name given to the features in the dataset. Default: "X".
        label_name: str, optional
            Name given to the labels in the dataset. Default: "y".

        Returns
        -------
        dataset: MultiDataset
            MultiDataset instance.

        Raises
        ------
        ValueError
            If features and labels are not np.ndarray or if they have different number of samples.
        """
        if labels is not None:
            if not isinstance(features, np.ndarray) or not isinstance(labels, np.ndarray):
                raise ValueError(f"features and labels must be np.ndarray, got {type(features)} and {type(labels)}.")

            if features.shape[0] != labels.shape[0]:
                raise ValueError(
                    "features and labels must have the same number of samples, got "
                    f"{features.shape[0]} and {labels.shape[0]}."
                )

        _features_dataframes = {feature_name: pandas.DataFrame(features)}
        _labels_dataframes = {label_name: pandas.DataFrame(labels)}

        return cls(
            features_dataframes=_features_dataframes,
            labels_dataframes=_labels_dataframes,
        )

    @classmethod
    def from_torch(
        cls,
        features: torch.Tensor,
        labels: Union[torch.Tensor, None] = None,
        feature_name: str = "X",
        label_name: str = "y",
    ) -> MultiDataset:
        """Create a MultiDataset instance from torch tensors.

        Parameters
        ----------
        features: torch.Tensor
            Features tensor as torch.Tensor, must be 2D.
        labels: Union[torch.Tensor, None], optional
            Labels tensor as torch.Tensor, must be 2D.
        feature_name: str, optional
            Name given to the features in the dataset. Default: "X".
        label_name: str, optional
            Name given to the labels in the dataset. Default: "y".

        Returns
        -------
        dataset: MultiDataset
            MultiDataset instance.

        Raises
        ------
        ValueError
            If features and labels are not torch.Tensor or if they have different number of samples.
        """
        if labels is not None:
            if not isinstance(features, torch.Tensor) or not isinstance(labels, torch.Tensor):
                raise ValueError(f"features and labels must be torch.Tensor, got {type(features)} and {type(labels)}.")

        return cls.from_numpy(
            features=features.cpu().numpy(),
            labels=labels.cpu().numpy() if labels is not None else None,
            feature_name=feature_name,
            label_name=label_name,
        )


class MultiDatasetSplit(MultiDataset):
    def __init__(  # pylint: disable=super-init-not-called
        self,
        base_dataset: Union[MultiDataset, MultiDatasetSplit],
        indices: Sequence[int],
    ) -> None:
        subset = MultiDataset.get_subset(base_dataset, indices)
        self.__dict__.update(subset.__dict__)
        self.base_dataset = base_dataset
