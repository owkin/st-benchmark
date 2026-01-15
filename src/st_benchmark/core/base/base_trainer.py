"""Interface to implement trainers."""

from __future__ import annotations

import abc
import pathlib
from typing import Any, Dict, Optional, Tuple, Union

import dill

from st_benchmark.core.data import types
from st_benchmark.core.data import multidataset


class BaseTrainer(abc.ABC):
    """Base trainer class.

    A trainer is an object used to fit a machine learning model, compute performance metrics, and perform inference.

    Attributes
    ----------
    seed: int, default = 123
        Seed for pseudo-random number generation.
    output_dir: str or pathlib.Path
        Path where the trainer can store its outputs (e.g., checkpoints).
    context_hash: str, optional
        Hash that uniquely identifies the context (parameters & data) in which the trainer was created.
        For instance, can be a hash of a :class:`st_benchmark.config.core.StBenchmarkConfig` object.
    """

    def __init__(self) -> None:
        self._context_hash = None
        self._output_dir = None
        self._seed = 123
        super().__init__()

    def set_seed(self, seed: int):
        self._seed = seed

    def set_output_dir(self, output_dir: Union[str, pathlib.Path]):
        self._output_dir = output_dir
        if output_dir is not None:
            self._output_dir = pathlib.Path(output_dir)

    def set_context_hash(self, context_hash: str):
        self._context_hash = context_hash

    @property
    def seed(self):
        return self._seed

    @property
    def context_hash(self):
        return self._context_hash

    @property
    def output_dir(self) -> Union[pathlib.Path, None]:
        return self._output_dir

    @abc.abstractmethod
    def fit(
        self,
        train_dataset: multidataset.MultiDatasetSplit,
        val_dataset: multidataset.MultiDatasetSplit,
        fold_id: Union[int, str],
    ) -> BaseTrainer:
        return self

    @abc.abstractmethod
    def evaluate(
        self,
        train_dataset: Optional[multidataset.MultiDatasetSplit] = None,
        val_dataset: Optional[multidataset.MultiDatasetSplit] = None,
        fold_id: Optional[Union[int, str]] = None,
    ) -> Dict[str, float]:
        return {}

    def predict(  # pylint: disable=redundant-returns-doc
        self, dataset: multidataset.MultiDatasetSplit
    ) -> Tuple[Dict[str, types.Array], Any]:
        """Run inference on a dataset.

        Parameters
        ----------
        dataset: MultiDatasetSplit
            Dataset on which to run inference.

        Returns
        -------
        predictions: Dict[str, np.ndarray]
            Dictionary containing predictions for each task (e.g. predictions["survival"])
        extras: Any
            Any other output of the model. Examples:
            * Reconstructions from an autoencoder
            * Attention weights
            * Chowder scores

        Raises
        ------
        NotImplementedError
            If child class does not implement the method.
        """
        del dataset
        raise NotImplementedError("predict() method not implemented by trainer")

    def predict_batch(  # pylint: disable=redundant-returns-doc
        self, batch: types.Batch
    ) -> Tuple[Dict[str, types.Array], Any]:
        """Run inference on a batch.

        Parameters
        ----------
        batch: types.Batch
            Dictionary structured as
            batch["features"] = {"modality_1": Array, "modality_2": Array, ...},
            containing data on which to apply the model.

        Returns
        -------
        predictions: Dict[str, np.ndarray]
            Dictionary containing predictions for each task (e.g. predictions["survival"])
        extras: Any
            Any other output of the model. Examples:
            * Reconstructions from an autoencoder
            * Attention weights
            * Chowder scores

        Raises
        ------
        NotImplementedError
            If child class does not implement the method.
        """
        del batch
        raise NotImplementedError("predict_batch() method not implemented by trainer")

    def save(self, filename: Union[pathlib.Path, str]) -> pathlib.Path:
        """Save object to a pickle file using dill.

        dill (https://github.com/uqfoundation/dill) is a module that extends python's pickle. For instance,
        while pickle cannot serialize lambda functions, dill can.

        Parameters
        ----------
        filename: str or pathlib.Path
            Filename (.pickle suffix added) where to store the object.

        Returns
        -------
        filename_with_suffix: str or pathlib.Path
            Filename with .pickle suffix.
        """
        filename_with_suffix = pathlib.Path(filename).with_suffix(".pickle")
        filename_with_suffix.parent.mkdir(parents=True, exist_ok=True)
        with filename_with_suffix.open("wb") as ff:
            dill.dump(self, ff)
        return filename_with_suffix

    @classmethod
    def load(cls, filename: Union[pathlib.Path, str]):
        """Load object from a file.

        Parameters
        ----------
        filename: str or pathlib.Path
            Filename (.pickle suffix added) from where to load the object.

        Returns
        -------
        obj: BaseTrainer
            Loaded object.
        """
        del cls
        filename = pathlib.Path(filename).with_suffix(".pickle")
        with filename.open("rb") as ff:
            obj = dill.load(ff)
        return obj
