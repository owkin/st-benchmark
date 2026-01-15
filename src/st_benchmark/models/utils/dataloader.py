"""Base dataloader class for adata (alignment transforms)."""

import copy
import logging

import numpy as np
import torch
from scvi.data import AnnDataManager
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    Sampler,
    SequentialSampler,
)


logger = logging.getLogger(__name__)


class AnnDataLoader(DataLoader):
    """DataLoader for loading tensors from AnnData objects.

    Parameters
    ----------
    adata_manager: AnnDataManager
        :class:`~scvi.data.AnnDataManager` object with a registered AnnData object.
    indices: (list[int]|list[bool]|None) = None
        The indices of the observations in `adata_manager.adata` to load.
    batch_size: int = 128
        Minibatch size to load each iteration. If `distributed_sampler` is `True`,
        refers to the minibatch size per replica. Thus, the effective minibatch
        size is `batch_size` * `num_replicas`.
    shuffle: bool = False
        Whether the dataset should be shuffled prior to sampling.
    sampler: (Sampler|None) = None
        Defines the strategy to draw samples from the dataset. Can be any Iterable with __len__
        implemented. If specified, shuffle must not be specified. By default, we use a custom
        sampler that is designed to get a minibatch of data with one call to __getitem__.
    drop_last: bool = False
        If `True` and the dataset is not evenly divisible by `batch_size`, the last
        incomplete batch is dropped. If `False` and the dataset is not evenly divisible
        by `batch_size`, then the last batch will be smaller than `batch_size`.
    data_and_attributes: (list[str]|dict[str, np.dtype]|None) = None
        Dictionary with keys representing keys in data registry (``adata_manager.data_registry``)
        and value equal to desired numpy loading type (later made into torch tensor) or list of
        such keys. A list can be used to subset to certain keys in the event that more tensors than
        needed have been registered. If ``None``, defaults to all registered data.
    iter_ndarray: bool = False
        Whether to iterate over numpy arrays instead of torch tensors

    **kwargs
        Additional keyword arguments passed into :class:`~torch.utils.data.DataLoader`.

    Notes
    -----
    If `sampler` is not specified, a :class:`~torch.utils.data.BatchSampler` instance is
    passed in as the sampler, which retrieves a minibatch of data with one call to
    :meth:`~scvi.data.AnnTorchDataset.__getitem__`. This is useful for fast access to
    sparse matrices as retrieving single observations and then collating is inefficient.
    """

    def __init__(
        self,
        adata_manager: AnnDataManager,
        indices: np.ndarray | list[int] | list[bool] | None = None,
        batch_size: int = 128,
        shuffle: bool = False,
        sampler: Sampler | None = None,
        drop_last: bool = False,
        data_and_attributes: list[str] | dict[str, np.dtype] | None = None,
        iter_ndarray: bool = False,
        device: str | torch.device | None = None,
        **kwargs,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if indices is None:
            indices = np.arange(adata_manager.adata.shape[0])
        else:
            if hasattr(indices, "dtype") and indices.dtype is np.dtype("bool"):
                indices = np.where(indices)[0].ravel()
            indices = np.asarray(indices)
        self.indices = indices
        self.dataset = adata_manager.create_torch_dataset(
            indices=indices,
            data_and_attributes=data_and_attributes,
            # load_sparse_tensor=sparse.issparse(adata_manager.adata.X),
            load_sparse_tensor=False,
        )
        # self.dataset.dataset.data["X"] = csr_matrix(self.dataset.dataset.data["X"])  # type: ignore
        if "num_workers" not in kwargs:
            kwargs["num_workers"] = 31  # Increased from 0 for better performance

        self.kwargs = copy.deepcopy(kwargs)

        # custom sampler for efficient minibatching on sparse matrices
        if sampler is None:
            sampler_cls = SequentialSampler if not shuffle else RandomSampler
            sampler = BatchSampler(
                sampler=sampler_cls(self.dataset),
                batch_size=batch_size,
                drop_last=drop_last,
            )
            # do not touch batch size here, sampler gives batched indices
            # This disables PyTorch automatic batching, which is necessary
            # for fast access to sparse matrices
            self.kwargs.update({"batch_size": None, "shuffle": False})

        self.kwargs.update({"sampler": sampler})

        if iter_ndarray:
            self.kwargs.update({"collate_fn": lambda x: x})

        super().__init__(
            dataset=self.dataset,
            **self.kwargs,
        )
