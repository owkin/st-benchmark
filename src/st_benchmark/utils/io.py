"""Utils for saving/loading objects and information related to experiment management."""

import json
import pathlib
import sys
import traceback
from typing import List, NamedTuple, Union

import dill
import numpy as np
import pandas
from loguru import logger

from st_benchmark.config import core as config_core


class DataSplitInfo(NamedTuple):
    train_indices_: np.ndarray
    val_indices_: np.ndarray
    train_ids: List[Union[str, int]]
    val_ids: List[Union[str, int]]

    @property
    def train_indices(self):
        logger.warning(
            "[deprecation warning] Accessing DataSplitInfo.train_indices. "
            "Prefer SplitInfo.train_ids, since train_indices may not ensure reproducibility. "
        )
        return self.train_indices_

    @property
    def val_indices(self):
        logger.warning(
            "[deprecation warning] Accessing DataSplitInfo.val_indices. "
            "Prefer DataSplitInfo.val_ids, since train_indices may not ensure reproducibility. "
        )
        return self.val_indices_

    def __str__(self):
        return f"DataSplitInfo object:\n   train_ids: {str(self.train_ids)}\n   val_ids: {str(self.val_ids)}"

    def get_dataframe(self):
        df = pandas.DataFrame.from_dict(
            {
                "id": self.train_ids + self.val_ids,
                "split": ["train"] * len(self.train_ids) + ["validation"] * len(self.val_ids),
            }
        ).set_index("id")
        return df

    def save(self, filename):
        df = self.get_dataframe()
        fname = pathlib.Path(filename).with_suffix(".csv")
        fname.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(fname)
        return fname

    @classmethod
    def load(cls, filename):
        df = pandas.read_csv(filename, index_col=0)
        train_ids = list(df[df.split == "train"].index.values)
        val_ids = list(df[df.split == "validation"].index.values)
        return cls(
            train_indices_=None,
            val_indices_=None,
            train_ids=list(train_ids),
            val_ids=list(val_ids),
        )


def pickle_obj(filename, obj):
    file = pathlib.Path(filename).with_suffix(".pickle")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as ff:
        dill.dump(obj, ff)
    return file


def unpickle_obj(filename):
    file = pathlib.Path(filename)
    with file.open("rb") as ff:
        obj = dill.load(ff)
    return obj


def load_config_from_pickle_file(config_file: str) -> config_core.StBenchmarkConfig:
    config_file = pathlib.Path(config_file)
    with config_file.open("rb") as ff:
        config = dill.load(ff)
    assert isinstance(config, config_core.StBenchmarkConfig)
    return config


def log_exception():
    """Source: https://stackoverflow.com/a/49613561."""
    # Get current system exception
    ex_type, ex_value, ex_traceback = sys.exc_info()
    # Extract unformatter stack traces as tuples
    trace_back = traceback.extract_tb(ex_traceback)
    # Format stacktrace
    stack_trace = []
    for trace in trace_back:
        stack_trace.append(
            "File : %s , Line : %d, Func.Name : %s, Message : %s"  # pylint: disable=C0209
            % (trace[0], trace[1], trace[2], trace[3])
        )
    logger.error("Exception type : %s " % ex_type.__name__)  # pylint: disable=C0209
    logger.error("Exception message : %s" % ex_value)  # pylint: disable=C0209
    logger.error("Stack trace : %s" % "\n".join(stack_trace))  # pylint: disable=C0209


def safe_serialize_json(obj, filename):
    """Save object as json file without raising exceptions.

    Source: https://stackoverflow.com/a/56138540/5691288

    Parameters
    ----------
    obj: dict
        Dictionary to be serialized.
    filename: str or pathlib.Path
        Path to save json file.

    Returns
    -------
    filename_with_suffix: pathlib.Path
        Filename with .json suffix, which is appended in case input does not contain the suffix.
    """
    filename_with_suffix = pathlib.Path(filename).with_suffix(".json")
    del filename

    def default(obj):
        try:
            return str(obj)
        except Exception:
            return f"<<non-serializable: {type(obj).__qualname__}>>"

    with open(filename_with_suffix, "w") as ff:
        json.dump(obj, ff, sort_keys=True, indent=4, separators=(",", ": "), default=default)

    return filename_with_suffix
