"""Dataset class to store a single modality or a single label."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas
import torch.utils.data
import tqdm
from loguru import logger
from scipy import sparse
from scipy.sparse import sparray


class Dataset(torch.utils.data.Dataset):
    """Dataset class to store features of a single modality or labels of a single
    task.

    Parameters
    ----------
    data: Union[pandas.DataFrame, types.Array]
        Either a pandas DataFrame or a numpy ndarray.
        If it is a dataframe, it may contain either the data directory, or a path to the data.
        If it contains a path, you must give a data_load_fn as a parameter, that loads the features given
        a row of the dataframe.
    index: array-like, optional
        Index name for each data row. Ignored if data is a pandas.DataFrame (which already contains this info).
    columns: array-like, optional
        Name of each data column. Ignored if data is pandas.DataFrame (which already contains this info).
    indices: numpy array, optional
        If only a subset of the data is to be used, integer indices of the elements corresponding to the subset.
        Be mindful that this is not the same as the index of the dataset (yes, the naming is confusing for now, sorry).
    data_load_fn: Callable[[pandas.Series], np.ndarray], optional
        If data is a pandas.DataFrame, this function specifies how to load the data given a row of the dataframe.
    preload_data: bool, default = False
        If True, preloads all the data into memory.
    index_mode: Union[str, int]
        If "sample_wise", __getitem__ accepts an integer i as input and
        returns the sample corresponding to the i-th row of the dataset.
        If integer equal to L, __getitem__ accepts an L-th level index as input and
        returns the concatenation of all the samples corresponding to that index.
        Default: "sample_wise".
    """

    def __init__(
        self,
        data: Union[pandas.DataFrame, np.ndarray],
        index: Optional[Sequence[Union[str, int]]] = None,
        columns: Optional[Sequence[str]] = None,
        indices: Optional[np.ndarray] = None,
        data_load_fn: Optional[Callable[[pandas.Series], np.ndarray]] = None,
        preload_data: bool = False,
        index_mode: Union[str, int] = "sample_wise",
    ) -> None:
        super().__init__()
        self._data = data
        self._indices = None
        self._index_mode = index_mode
        self.set_indices(indices)

        if self.index_mode != "sample_wise" and preload_data:
            logger.warning(
                "Non-sample-wise indexing may not work properly if data is preloaded. "
                "This is because we cannot ensure that each preloaded sample has "
                "the same shape, which can cause concatenation errors. "
            )

        if not isinstance(self._data, pandas.DataFrame):
            if index is not None:
                self._index = pandas.Index(index)
            elif hasattr(self._data, "index"):
                self._index = pandas.Index(self._data.index)
            else:
                self._index = pandas.Index(np.arange(self._data.shape[0]))
            if columns is not None:
                self._columns = np.array(columns)
            elif hasattr(self._data, "columns"):
                self._columns = np.array(self._data.columns)
            else:
                assert self._data.ndim >= 2
                n_cols = self._data.shape[1]
                self._columns = np.array([str(ii) for ii in range(n_cols)])
        else:
            self._index = self._data.index
            self._columns = np.array(self._data.columns)
        if data_load_fn is not None:
            self._loaded_data = CustomLoadedData(self._data, data_load_fn=data_load_fn, preload_data=preload_data)
        else:
            self._loaded_data = None

        self._data_load_fn = data_load_fn
        self._preload_data = preload_data

        # make arrays read only
        self._index.values.flags.writeable = False
        self._columns.flags.writeable = False

    @property
    def has_preloaded_data(self):
        return self._loaded_data is not None and self._loaded_data.has_preloaded_data

    @property
    def _needs_call_to_load_fn(self):
        return self._loaded_data is not None

    @property
    def indices(self):
        return self._indices

    @property
    def index(self):
        return self._index[self.indices]

    @property
    def columns(self):
        return self._columns

    @property
    def is_dataframe(self) -> bool:
        return isinstance(self._data, pandas.DataFrame)

    @property
    def is_ndarray(self) -> bool:
        return isinstance(self._data, np.ndarray)

    @property
    def is_csr_array(self) -> bool:
        return isinstance(self._data, sparse.csr_array)

    @property
    def data(self) -> Union[pandas.DataFrame, np.ndarray, sparse.csr_array]:
        if self.is_dataframe:
            return self._data.iloc[self.indices]
        if self.is_csr_array:
            return self._data[self.indices, :]
        return self._data[self.indices]

    @property
    def loaded_data(self) -> Union[Sequence[np.ndarray], np.ndarray]:
        if not self._loaded_data.has_preloaded_data:
            raise RuntimeError("Dataset has no loaded data.")
        return self._loaded_data[self.indices]

    @property
    def is_multiindex(self) -> bool:
        if len(self._index) == 0:
            return False
        return isinstance(self._index[0], tuple)

    @property
    def index_mode(self) -> Union[str, int]:
        return self._index_mode

    def set_index_mode(self, index_mode: Union[str, int]):
        self._index_mode = index_mode
        return self

    def get_index(self, level: Union[int, str] = 0):
        """Get the index of the dataset.

        Parameters
        ----------
        level: Union[int, str]
            If the index is a multiindex, return the level-th level of the index if
            given an int, or the corresponding level given a string.
            Otherwise, return the index as is.

        Returns
        -------
        index: np.ndarray
            The index of the dataset.

        Raises
        ------
        ValueError
            If level is invalid.
        """
        if self.is_multiindex:
            if isinstance(level, int) and level >= len(self.index[0]):
                raise ValueError(f"Cannot get level {level} of multiindex with {len(self.index[0])} levels.")
            if isinstance(level, str) and level not in self.index.names:
                raise ValueError(f"Cannot get level {level} of multiindex with levels {self.index.names}.")
            # notice that self.index is already a subset of self._index, so we don't need to map it
            return self.index.get_level_values(level)
        if level != 0:
            raise ValueError(f"Cannot get level {level} of non-multiindex.")
        return self.index

    def set_indices(self, indices: np.ndarray):
        if indices is None:
            self._indices = np.arange(self._data.shape[0])
        else:
            self._indices = indices
        return self

    def load_data(self):
        self._loaded_data.load_data()

    def __len__(self) -> int:
        return len(self._indices)

    def _get_item_sample_wise(self, index: Union[int, list, np.ndarray]):
        # map to subset
        index = self.indices[index]
        # get data
        if self._needs_call_to_load_fn:
            item = self._loaded_data[index]
        elif self.is_dataframe:
            item = np.array(self._data.iloc[index].values)
        elif self.is_ndarray:
            item = self._data[index].copy()
        elif self.is_csr_array:
            item = self._data[[index], :].copy()
        else:
            raise RuntimeError()
        return item

    def _get_item_multiindex(self, index: Union[int, str]):
        # Find all indices idx such that self.index[idx] == index
        assert self._index_mode != "sample_wise"
        level = self._index_mode
        # notice that the output of get_index is already a subset of self._index, so we don't need to map it
        indices = np.where(self.get_index(level=level) == index)[0]
        if len(indices) == 0:
            raise IndexError(f"Index {index} at level {level} not found.")
        if len(indices) == 1:
            return self._get_item_sample_wise(indices[0])
        return self._get_item_sample_wise(indices)

    def __getitem__(self, index):
        if self.index_mode == "sample_wise":
            return self._get_item_sample_wise(index)
        return self._get_item_multiindex(index)

    def get_array(self) -> np.ndarray | sparse.csr_array:
        # NOTE: self.data, self.loaded_data and self.index subsets are already selected from self.indices
        if self._needs_call_to_load_fn:
            if not self.has_preloaded_data:
                logger.warning("Calling Dataset.get_array() when data_load_fn is not None can be very slow.")
                self.load_data()
            assert self.has_preloaded_data
            arr = self.loaded_data

        elif self.is_dataframe:
            arr = self.data.values
        elif self.is_ndarray:
            arr = self.data
        elif self.is_csr_array:
            arr = self.data
            if hasattr(self, "index"):
                arr.index = self.index
            if hasattr(self, "columns"):
                arr.columns = self.columns
        else:
            raise RuntimeError()

        # prevent changes
        if self.is_csr_array:
            arr.data.flags.writeable = False
        else:
            arr.flags.writeable = False

        return arr

    @classmethod
    def get_subset(cls, dataset: Dataset, indices: np.ndarray):
        # don't build using dataset.data which depends on dataset.indices
        subset = cls(
            data=dataset._data,  # pylint: disable=protected-access
            index=dataset._index,  # pylint: disable=protected-access
            columns=dataset._columns,  # pylint: disable=protected-access
            indices=dataset._indices,  # pylint: disable=protected-access
            data_load_fn=dataset._data_load_fn,  # pylint: disable=protected-access
            preload_data=False,
            index_mode=dataset._index_mode,  # pylint: disable=protected-access
        )
        # make sure data is not copied
        assert id(subset._data) == id(dataset._data)  # pylint: disable=protected-access

        # get preloaded data
        if dataset.has_preloaded_data:
            subset._loaded_data = dataset._loaded_data  # pylint: disable=protected-access

        # change indices in subset
        subset.set_indices(dataset.indices[indices])
        return subset


class CustomLoadedData:
    """Handle the logic on data loading.

    Dataset that implement a getitem method, which
    allows data loading on the fly, or preloading.
    Importantly, this method can be called with Sequence of indexes,
    and benefit from numpy when possible.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Need to be a pandas DataFrame, as data_load_fn expects a row or a dataframe.
        If it is a dataframe, it may contain either the data directory, or a path to the data.
        If it contains a path, you must give a data_load_fn as a parameter, that loads the features given
        a row of the dataframe.
    data_load_fn: Callable[[pandas.Series], np.ndarray]
         this function specifies how to load the data given a row of the dataframe.
    preload_data: bool, default = False
        If True, preloads all the data into memory.
    """

    def __init__(
        self,
        dataframe: pandas.DataFrame,
        data_load_fn: Callable[[pandas.Series], np.ndarray],
        preload_data: bool = False,
    ) -> None:
        self._data = dataframe

        self._data_load_fn = data_load_fn
        self._preload_data = preload_data

        self._loaded_data = None

        if self._preload_data:
            self.load_data()

    @property
    def has_preloaded_data(self) -> bool:
        return (self._loaded_data is not None) and (len(self._loaded_data) > 0)

    def __len__(self) -> int:
        return len(self._data.index)

    def __getitem__(self, index):
        if self.has_preloaded_data:
            item = self._loaded_data[index]
        else:
            item = self._data_load_fn(self._data.iloc[index])
        return item

    def load_data(self):
        if self.has_preloaded_data:
            logger.warning("Dataset already has loaded data.")
            return
        _loaded_data_features = []
        logger.info("\nPreloading data...")
        # TODO: parallelize
        # TODO: try to use self._data_load_fn with full self._data.
        feat_shape = None
        all_same_shape = True
        for _, row in tqdm.tqdm(self._data.iterrows(), total=len(self), desc="[preloading]"):
            feat = self._data_load_fn(row)
            if feat_shape is None:
                if isinstance(feat, np.ndarray):
                    feat_shape = feat.shape
            else:
                all_same_shape &= feat_shape == feat.shape
            # make feat read only
            if isinstance(feat, dict):
                for _, v in feat.items():
                    if v is not None:
                        v.flags.writeable = False
            else:
                feat.flags.writeable = False
            # append
            _loaded_data_features.append(feat)

        if all_same_shape:
            self._loaded_data = np.array(_loaded_data_features)
        else:
            self._loaded_data = np.array(_loaded_data_features, dtype=object)
        self._loaded_data.flags.writeable = False
