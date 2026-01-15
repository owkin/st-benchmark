"""Functions to define experiment pipeline: data-> split -> transforms -> training."""

import abc
import pathlib
from typing import Callable, List, Sequence, Tuple, Union

from loguru import logger

from st_benchmark.core.data import multidataset, multidataset_mpi
from st_benchmark.core.base import base_transform
from st_benchmark.utils import io as io_utils
from st_benchmark.core.data.lazylist import LazyList
from st_benchmark.config import core as config_core

TrainIndices = Sequence[int]
ValidationIndices = Sequence[int]


def load_dataset(
    config_data: config_core.DataConfig, use_dataset_server: bool = False
) -> Union[multidataset.MultiDataset, multidataset_mpi.MultiDatasetClient]:
    """Load MultiDataset given a data configuration object.

    Parameters
    ----------
    config_data: config_core.DataConfig
        Data configuration
    use_dataset_server: bool, default=False
        If True, use for MultiDatasetSever that is running in another process (with the same config_data)

    Returns
    -------
    Either a :class:`st_benchmark.core.multidataset.MultiDataset` or a
    :class:`st_benchmark.core.multidataset_mpi.MultiDatasetClient` instance.
    """
    if use_dataset_server:
        full_dataset = multidataset_mpi.MultiDatasetClient(config_data=config_data)
        return full_dataset
    return multidataset.MultiDataset.from_data_config(config_data)


def split_dataset(  # pylint: disable=missing-raises-doc
    full_dataset: multidataset.MultiDataset,
    data_split_method: Callable[[multidataset.MultiDataset], Sequence[Tuple[TrainIndices, ValidationIndices]]],
) -> Sequence[Tuple[multidataset.MultiDatasetSplit, multidataset.MultiDatasetSplit]]:
    """Split a dataset into a sequence of (train, validation) datasets.

    Parameters
    ----------
    full_dataset: multidataset.MultiDataset
        Dataset containing all the data.
    data_split_method:
        Function that returns a sequence of train and validation indices.
        See :func:`st_benchmark.core.cross_val_split.default_split` for an example.

    Returns
    -------
    train_datasets, val_datasets: Sequence[Tuple[multidataset.MultiDatasetSplit, multidataset.MultiDatasetSplit]]
        Sequence of train and validation datasets.
    """
    if data_split_method is None:
        raise RuntimeError("data_split_method must be defined in config.experiment")
    train_and_validation_indices = data_split_method(full_dataset)
    all_train_indices = [aux[0] for aux in train_and_validation_indices]
    all_validation_indices = [aux[1] for aux in train_and_validation_indices]

    train_datasets = [
        multidataset.MultiDatasetSplit(base_dataset=full_dataset, indices=indices) for indices in all_train_indices
    ]
    validation_datasets = [
        multidataset.MultiDatasetSplit(base_dataset=full_dataset, indices=indices) for indices in all_validation_indices
    ]

    return train_datasets, validation_datasets


def train_transforms(
    config_transform: config_core.TransformConfig,
    train_datasets: List[multidataset.MultiDatasetSplit],
) -> List[base_transform.BaseTransform]:
    """Train data transformations for a list of datasets.

    Parameters
    ----------
    config_transform: config_core.TransformConfig
        Transform configuration.
    train_datasets: List[multidataset.MultiDatasetSplit]
        Datasets on which to train transformations.
    Returns
    -------
    List of transformations, with the same length as train_datasets.
    """
    logger.info("Training transforms...")
    if config_transform.train_transform_fn is not None:
        # Get additional datasets if required
        other_datasets_configs = config_transform.other_datasets
        other_datasets = None
        if other_datasets_configs:
            other_datasets = {}
            for dataset_name in other_datasets_configs:
                logger.info(f"Loading extra dataset for train_transform: {dataset_name}")
                dataset_config = other_datasets_configs[dataset_name]
                other_datasets[dataset_name] = load_dataset(dataset_config, use_dataset_server=False)
        # Train transforms using train_transform_fn
        train_transform_fn = config_transform.train_transform_fn
        transforms_for_all_folds = train_transform_fn(train_datasets=train_datasets, other_datasets=other_datasets)
        if not isinstance(transforms_for_all_folds, LazyList):
            # assume the user knows what they're doing if using LazyList,
            # the length check can be done by the function used by LazyList
            assert len(transforms_for_all_folds) == len(train_datasets), "One transform is required for each fold"
    else:
        transforms_for_all_folds = [None] * len(train_datasets)

    return transforms_for_all_folds


def fit_trainer(
    config_trainer: config_core.TrainerConfig,
    train_dataset: multidataset.MultiDatasetSplit,
    val_dataset: multidataset.MultiDatasetSplit,
    fold_id: Union[str, int] = 0,
    transform: base_transform.BaseTransform = None,
    seed: int = 123,
    output_dir: Union[str, pathlib.Path] = None,
    save_trainer: bool = False,
    force_run: bool = False,
    config_context_hash: str = None,
    previous_trainer: abc.ABCMeta = None,
):
    """Fit a trainer instance.

    Parameters
    ----------
    config_trainer: config_core.TrainerConfig
        Trainer configuration, containing the trainer constructor.
    train_dataset: multidataset.MultiDatasetSplit
        Dataset for training.
    val_dataset: multidataset.MultiDatasetSplit,
        Dataset for validation.
    fold_id: Union[str, int], default = 0
        Fold id, that identifies the train/validation split
    transform: base_transform.BaseTransform, default = None
        Transformation to be set in the datasets.
    seed: int, default = 123
        Seed for pseudo-random number generation.
        Used to call the method :meth:`st_benchmark.core.base_trainer.BaseTrainer.set_seed`
    output_dir: Union[str, pathlib.Path], default = None
        Path to store trainer (after fit) and data split info (train/validation indices)
    save_trainer: bool, default = False
        If True, save trainer after a call to :meth:`st_benchmark.core.base_trainer.BaseTrainer.fit`
    force_run: bool, default = False
        If True, fit trainer even if a trainer with the same config_context_hash has already been saved
        in output_dir. Only checked if config_context_hash and output_dir are not None.
    config_context_hash: str, default = None
        Hash representing the configuration of the trainer and its context, e.g., a hash of the full
        configuration :class:`st_benchmark.config.core.StBenchmarkConfig`. It is assumed that two trainers created and trained
        with the same config_context_hash are identical.
    previous_trainer: abc.ABCMeta, default = None
        If not None, will use the previous_trainer instead of creating a new one, and call .fit() to continue
        training, default = None


    Returns
    -------
    trainer_obj, metrics:
        A fitted trainer instance and a dictionary of metrics computed by the trainer's
        :code:`evaluate()` method, after training.
    """
    if output_dir is not None:
        output_dir = pathlib.Path(output_dir)
        trainer_fname = output_dir / "trainer.pickle"

    trainer_from_file = None
    # Check if trainer has already been trained with the **same** configuration.
    # If so, do not retrain, unless flags[force_run] is True
    if (output_dir is not None) and (config_context_hash is not None):
        if trainer_fname.is_file():
            logger.warning(
                f"[Fold {fold_id}] Loading previously trained trainer & checking its config. "
                f"Loading from: {trainer_fname}."
            )
            try:
                trainer_class = config_trainer.trainer_class
                trainer_from_file = trainer_class.load(trainer_fname)
                if trainer_from_file.context_hash != config_context_hash:
                    trainer_from_file = None
            except Exception:
                trainer_from_file = None
        if force_run:
            trainer_from_file = None

    # Setup transforms
    train_dataset.set_transform(transform)
    val_dataset.set_transform(transform)

    # Save train/val indices & ids
    train_ids = train_dataset.get_dataframe_indices()
    val_ids = val_dataset.get_dataframe_indices()
    split_info = io_utils.DataSplitInfo(
        train_indices_=train_dataset.indices,
        val_indices_=val_dataset.indices,
        train_ids=list(train_ids),
        val_ids=list(val_ids),
    )

    # If using previously trained object
    if trainer_from_file:
        trainer_obj = trainer_from_file
        logger.warning(
            f"[Fold {fold_id}] Using previously trained trainer: "
            "a trainer object with identical config has already been saved. "
            "Set flag --force_run=True to re-train from scratch."
        )
    # If a previous trainer was passed, continue its fit (e.g. for optimization with early stopping)
    elif previous_trainer:
        trainer_obj = previous_trainer
    # If trainer must be created
    else:
        # Create trainer
        logger.info(f"[Fold {fold_id}] Instantiating trainer")
        trainer_obj = config_trainer.constructor()
        trainer_obj.set_context_hash(config_context_hash)
        trainer_obj.set_output_dir(output_dir)
        trainer_obj.set_seed(seed)

    # Fit trainer except if using a saved trainer
    if trainer_from_file is None:
        _ = trainer_obj.fit(train_dataset, val_dataset, fold_id)  # Dict[str, float] containing metrics

    #
    # Get metrics
    #
    metrics = trainer_obj.evaluate(
        train_dataset,
        val_dataset,
        fold_id,
    )  # Dict[str, float] containing metrics
    logger.info(f"[Fold {fold_id}] Metrics: {metrics}")

    if output_dir is not None:
        # Save trainer (if not previously saved)
        if save_trainer and (trainer_from_file is None):
            trainer_fname = trainer_obj.save(trainer_fname)
            logger.info(f"[Fold {fold_id}] Saved trainer at: {trainer_fname}.")

        # Store crossval info
        _ = io_utils.pickle_obj(output_dir / "cv_split_info.pickle", split_info)
        fname = split_info.save(output_dir / "cv_split_info.csv")
        logger.info(f"[Fold {fold_id}] Saved cross-val split info at: {str(fname)}.")

    return trainer_obj, metrics
