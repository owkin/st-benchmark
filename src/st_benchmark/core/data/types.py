"""Define types used in st_benchmark."""

from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Mapping, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from st_benchmark.core.data.multidataset import MultiDatasetSplit

try:
    import torch

    TORCH_IMPORTED = True
except ImportError:
    TORCH_IMPORTED = False


#
# Types (base)
#
Array = np.ndarray
ArrayTree = Union[Array, Iterable["ArrayTree"], Mapping[Any, "ArrayTree"]]
Scalar = Union[float, int]
Numeric = Union[Array, Scalar]
if TORCH_IMPORTED:
    Tensor = torch.Tensor
else:
    Tensor = Array


#
# Types (common)
#

Predictions = Array
Targets = Array
DataframeIndex = np.ndarray  # indices of predictions in dataframe
Metric = Callable[[Predictions, Targets, DataframeIndex], Scalar]

TaskName = str
MetricName = str
MetricsDict = Dict[MetricName, Metric]
MetricsPerTask = Dict[TaskName, MetricsDict]

if TYPE_CHECKING:
    TrainDataset = MultiDatasetSplit
    ValidationDataset = MultiDatasetSplit
else:
    # Forward references for runtime
    TrainDataset = "MultiDatasetSplit"
    ValidationDataset = "MultiDatasetSplit"

#
# Types (JAX)
#

Params = ArrayTree
States = ArrayTree
Batch = ArrayTree
RngKey = Array
Info = Dict[str, Scalar]
LossFn = Callable[[Params, RngKey, Batch], Tuple[Scalar, Info]]
PredictionFn = Callable[[Params, RngKey, Batch], Tuple[ArrayTree, Info]]
ParamInitFn = Callable[[RngKey, Batch], ArrayTree]
BuildModelFn = Callable[[Batch, TrainDataset, ValidationDataset], Tuple[ParamInitFn, LossFn, PredictionFn]]


#
# Types (Torch)
#
LossModule = Callable[[Batch], Tuple[Tensor, Info]]
PredictionModule = Callable[[Batch], Tuple[Dict[str, Tensor], Info]]
BuildTorchModelFn = Callable[[Batch, TrainDataset, ValidationDataset], Tuple[LossModule, PredictionModule]]
