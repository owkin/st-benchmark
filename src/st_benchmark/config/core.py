"""Defines base classes for configurations."""

import abc
import dataclasses
from typing import Any, Callable, Dict, Sequence, Tuple, Union, Optional

import numpy as np
import pandas
import pathlib
from ml_collections import config_dict

from st_benchmark.core.data.multidataset import MultiDataset, MultiDatasetSplit
from st_benchmark.core.base.base_trainer import BaseTrainer
from st_benchmark.core.base.base_transform import BaseTransform
from st_benchmark.config import config_utils

#
# Useful types
#
ModalityName = str
TaskName = str
EnvironmentVariables = Dict[str, str]

FeaturesDataframes = Dict[ModalityName, pandas.DataFrame]
FoldId = Union[str, int]

LabelsDataframes = Dict[TaskName, pandas.DataFrame]
LoadFeaturesFunction = Callable[[pandas.Series], np.ndarray]

TrainDataset = MultiDatasetSplit
TrainDatasets = Sequence[MultiDatasetSplit]
TrainIndices = Sequence[int]
ValDataset = MultiDatasetSplit
ValidationIndices = Sequence[int]

OtherDatasets = Dict[str, MultiDataset]
OutputDir = str
Trainer = BaseTrainer


def _custom_repr(config):
    flat_config = config_utils.config2flat_dict(config)
    return flat_config.__repr__()  # pylint: disable=C2801


def _custom_str(config):
    flat_config = config_utils.config2flat_dict(config)
    return flat_config.__str__()  # pylint: disable=C2801


class _BaseConfig:
    """Base class for all configuration classes."""

    def to_flat(self):
        """Return a flat dictionary representation of the configuration."""
        return config_utils.config2flat_dict(self)

    def to_dict(self):
        """Return a dictionary representation of the configuration."""
        return dataclasses.asdict(self)

    def is_static(self):
        """Return True if the configuration is static, False otherwise.

        A configuration is static if its string representation does not contain
        pointers to objects in memory (e.g., <lambda> or 0x...).
        """
        config_str = str(self)
        _is_static = ("0x" not in config_str) and ("<lambda>" not in config_str)
        return _is_static

    @property
    def context_hash(self):
        """Return a hash of the configuration that can be used to identify it."""
        return config_utils.get_obj_hash(str(self))

    def get(self, key: str, default_value: Any = None) -> Union[Any, None]:
        """Get a configuration value by key.

        This function should have the same behavior of the dict `get` method.

        Parameters
        ----------
        key: str
            The name of the key to retrieve from the configuration.
        default_value: Any
            The default value to return if the configuration value can't be retrieved.
            By default, None will be returned.

        Returns
        -------
        Any or None
            The value associated with the key, or the default value if not found.
        """
        if not isinstance(key, str):
            raise TypeError(f"Expected `key` to be a str, got `{type(key).__name__}`")

        if hasattr(self, key):
            return getattr(self, key)

        return default_value


@dataclasses.dataclass
class ExperimentFlags:
    """Optional flags to run experiments.

    Parameters
    ----------
    comments: str
        Comments regarding the experiment, is stored in the summary file (.json)
    force_run: bool, default = False
        If True, run experiment even if previous results have been created & stored using the same config.
    use_dataset_server: bool, default = False
        If True, use MultiDatasetServer launched in another process, instead of loading data in the
        experiment process.
    sweep: str, default = None
        Name of sweep file.
    sweep_id: str, default = None
        Sweep identifier, optional string argument to :func:`get_config_sweep`
    n_sweep_workers: int, default = 1
        Number of processes used to run sweeps in parallel.
    """

    comments: str = ""
    force_run: bool = False
    use_dataset_server: bool = False
    sweep: str = None
    sweep_id: str = None
    n_sweep_workers: int = 1
    nested_run: bool = False


@dataclasses.dataclass
class ExperimentConfig(_BaseConfig):
    """Configure seed, experiment name, how to split data etc.

    Parameters
    ----------
    experiment_name: str
        Name identifying the experiment.
    seed: int
        Seed for pseudo-random number generation.
    save_transform: bool
        If true, save transform objects.
    save_trainer: bool
        If true, save trainer objects.
    data_split_method: callable
        Function that takes a dataset (:class:`~st_benchmark.core.multidataset.MultiDataset`) as input and returns
        a sequence of train and validation indices.
        For instance, can be used to define a repeated k-fold cross-validation.
        See :func:`~st_benchmark.core.cross_val_split.default_split` for an example.
    postprocessing_fn: callable
        Function that takes a trainer, a train dataset, a validation dataset, and an output folder.
        Can be used for any post processing task: validating on an external test set, running
        interpretability methods etc.
    """

    experiment_name: str = "default_experiment"
    seed: int = None
    save_transform: bool = False
    save_trainer: bool = False
    data_split_method: Callable[[MultiDataset], Sequence[Tuple[TrainIndices, ValidationIndices]]] = None
    postprocessing_fn: Callable[[Trainer, TrainDataset, ValDataset, OutputDir, FoldId], None] = None

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @classmethod
    def from_ml_collections(cls, config_experiment: config_dict.ConfigDict):
        data_split_method = config_utils.instantiate(config_experiment.get("data_split_method"), force_partial=True)
        postprocessing_fn = config_utils.instantiate(config_experiment.get("postprocessing_fn"), force_partial=True)

        save_transform = config_experiment.get("save_transform") or False
        save_trainer = config_experiment.get("save_trainer") or False
        seed = config_experiment.get("seed") or None

        return cls(
            experiment_name=config_experiment.experiment_name,
            seed=seed,
            save_transform=save_transform,
            save_trainer=save_trainer,
            data_split_method=data_split_method,
            postprocessing_fn=postprocessing_fn,
        )


@dataclasses.dataclass
class DataConfig(_BaseConfig):
    """Configure how to load data, how to align dataframe indices etc.

    Parameters
    ----------
    dataset_constructor: Callable[[], MultiDataset], default = None
        Method that constructs an instance of a MultiDataset.
        If given, all the other parameters are ignored.
    enabled_modalities: Sequence[str]
        Strings identifying data modalities to be loaded in the experiment.
    enabled_tasks: Sequence[str]
        Strings identifying tasks (labels) to be loaded in the experiment.
    modalities_loading: Dict[ModalityName, Callable[[], pandas.DataFrame]]
        Dictionary whose keys must contain enabled_modalities.
        For each modality m, modalities_loading[m] is a method that returns a dataframe containing data
        from the modality m. The dataframe must either contain features or paths to files containing the features.
    labels_loading: Dict[TaskName, Callable[[], pandas.DataFrame]]
        Dictionary whose keys must contain enabled_tasks.
        For each task t, labels_loading[t] is a method that returns a dataframe containing labels from the task t.
    metadata_loading: Callable[[], pandas.DataFrame]
        Function that returns a dataframe containing metadata.
    load_feature_fns: Dict[ModalityName, LoadFeaturesFunction]
        Dictionary whose keys must contain enabled_modalities.
        For a modality m, load_feature_fns[m] is a method that takes as input a row (pandas.Series) of the dataframe
        corresponding to the modality m, and returns a numpy array containing the features corresponding to that row.
        For example, the row may contain a filename, and the function can load a numpy array from the file.
    preload_features: bool
        If true, for all the modalities contained in the keys of load_feature_fns, preload the features when creating
        the dataset. For example, if the dataframe contains paths to histology features, preload the features to
        the memory before continuing.
    align_fn: callable
        Takes dictionaries containing features and labels dataframes, and returns dataframes where the indices
        are the same.
        Example: :func:`~st_benchmark.core.align.align_dataframes`.
    """

    dataset_constructor: Callable[[], MultiDatasetSplit] = None
    enabled_modalities: Sequence[ModalityName] = ()
    enabled_tasks: Sequence[TaskName] = ()
    modalities_loading: Dict[ModalityName, Callable[[], pandas.DataFrame]] = None
    labels_loading: Dict[TaskName, Callable[[], pandas.DataFrame]] = None
    metadata_loading: Callable[[], pandas.DataFrame] = None
    load_feature_fns: Dict[ModalityName, LoadFeaturesFunction] = None
    preload_features: bool = False
    align_fn: Callable[[FeaturesDataframes, LabelsDataframes], Tuple[FeaturesDataframes, LabelsDataframes]] = None

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @property
    def context_hash(self):
        if self.dataset_constructor is None:
            multidataset_params = config_dict.FrozenConfigDict(
                dict(
                    enabled_modalities=self.enabled_modalities,
                    enabled_tasks=self.enabled_tasks,
                    labels_loading=self.labels_loading,
                    modalities_loading=self.modalities_loading,
                    metadata_loading=self.metadata_loading,
                    load_feature_fns=self.load_feature_fns,
                    align_fn=self.align_fn,
                )
            )
        else:
            multidataset_params = config_dict.FrozenConfigDict(
                dict(dataset_constructor=self.dataset_constructor)
            )

        if "0x" in str(multidataset_params):
            raise RuntimeError("One or more parameters in config.data contain pointers to objects in memory.")
        return config_utils.get_obj_hash(str(multidataset_params))

    @classmethod
    def from_ml_collections(cls, config_data: config_dict.ConfigDict):
        # If no config is given, return an empty config.
        # This is the case when calling `meow_config.run_experiment` with an existing dataset.
        if config_data is None:
            return cls()
        # If a constructor is given, ignore other parameters
        if ("dataset_constructor" in config_data) and (config_data.dataset_constructor is not None):
            return cls(
                dataset_constructor=config_utils.instantiate(config_data.dataset_constructor, force_partial=True)
            )

        # Otherwise, convert other parameters to DataConfig format.
        enabled_modalities = config_data.get("enabled_modalities") or ()
        enabled_tasks = config_data.get("enabled_tasks") or ()
        modalities_loading = {}
        labels_loading = {}
        metadata_loading = None
        load_feature_fns = None
        preload_features = config_data.get("preload_features") or False
        align_fn = "default"

        if "multidataset_config" in config_data:
            raise ValueError("multidataset_config is not longer a valid field for config.data")

        if "load_config" in config_data:
            raise ValueError("load_config is not longer a valid field for config.data")

        if "modalities_loading" in config_data:
            modalities_loading = {
                key: config_utils.instantiate(val, force_partial=True)
                for key, val in config_data.modalities_loading.items()
            }

        if "labels_loading" in config_data:
            labels_loading = {
                key: config_utils.instantiate(val, force_partial=True)
                for key, val in config_data.labels_loading.items()
            }

        if "metadata_loading" in config_data:
            metadata_loading = config_utils.instantiate(config_data.metadata_loading, force_partial=True)

        if "load_feature_fns" in config_data and (config_data.load_feature_fns is not None):
            load_feature_fns = {
                key: config_utils.instantiate(val, force_partial=True)
                for key, val in config_data.load_feature_fns.items()
            }

        if "align_fn" in config_data:
            align_fn = config_utils.instantiate(config_data.align_fn, force_partial=True)

        assert set(enabled_modalities).issubset(set(modalities_loading.keys()))
        assert set(enabled_tasks).issubset(set(labels_loading.keys()))

        return cls(
            enabled_modalities=enabled_modalities,
            enabled_tasks=enabled_tasks,
            modalities_loading=modalities_loading,
            labels_loading=labels_loading,
            metadata_loading=metadata_loading,
            load_feature_fns=load_feature_fns,
            preload_features=preload_features,
            align_fn=align_fn,
        )


@dataclasses.dataclass
class TransformConfig(_BaseConfig):
    """Configure transforms to be applied to the data.

    Parameters
    ----------
    train_transform_fn: callable
        Function that takes a sequence of train datasets (and possibly other datasets), and returns a sequence
        of transformations to be applied to the data.
        Example: :func:`st_benchmark.transforms.rnaseq_preprocessing.train_rnaseq_transforms`
    other_datasets: Dict[str, DataConfig]
        Dictionary containing configurations to create load extras datasets that may be used (in addition to
        the train datasets) to learn a representation.
    """

    train_transform_fn: Callable[[TrainDatasets, OtherDatasets], Sequence[BaseTransform]] = None
    other_datasets: Dict[str, DataConfig] = None

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @classmethod
    def from_ml_collections(cls, config_transform: config_dict.ConfigDict):
        if config_transform is None:
            return cls()

        other_datasets = None
        if config_transform.get("other_datasets"):
            other_datasets = {
                key: DataConfig.from_ml_collections(val) for key, val in config_transform.other_datasets.items()
            }
        return cls(
            train_transform_fn=config_utils.instantiate(config_transform.train_transform_fn, force_partial=True),
            other_datasets=other_datasets,
        )


@dataclasses.dataclass
class TrainerConfig(_BaseConfig):
    """Constructor and kwargs to instantiate a trainer.

    Parameters
    ----------
    constructor: Callable[[], BaseTrainer]
        Trainer constructor.
    trainer_class: abc.ABCMeta
        Trainer class. Can be redundant with trainer constructor, but allows
        access to class methods that may not be accessible through the constructor
        (e.g., if the constructor is a function or functools.partial).
    """

    constructor: Callable[[], BaseTrainer] = None
    trainer_class: abc.ABCMeta = None

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @classmethod
    def from_ml_collections(cls, config_trainer: config_dict.ConfigDict):
        # "usual" ml_collections way, using _target_
        if "_target_" in config_trainer:
            trainer_class = config_utils.load_module(config_trainer._target_)  # pylint: disable=protected-access
            constructor = config_utils.instantiate(config_trainer, force_partial=True)
        # constructor and trainer class
        else:
            constructor = config_utils.instantiate(config_trainer.constructor, force_partial=True)
            trainer_class = config_utils.instantiate(config_trainer.trainer_class, force_partial=True)
        return cls(
            constructor=constructor,
            trainer_class=trainer_class,
        )

@dataclasses.dataclass
class OptunaConfig(_BaseConfig):
    """Configure optuna for experiment sweep / optimization.

    Parameters
    ----------
    early_stopping: bool
        Specify if the optuna trial is set up for using early stopping.
        When early stopping is used, a single train/test split is being optimized with possibility to stop
        according to the rules of an Optuna pruner.
        (!) Warning: If early_stopping is True and you're using a data_split_method (see ExperimentConfig)
        that returns several splits, only the first will be used in the optimization
        For early stopping to work properly, several things are needed:
        - This parameter must be set to True
        - `n_checkpoints` must be greater than 0
        - The `metric_selector` function passed on to optuna (in `optimize_experiment`)
        should return the latest value (greatest 'fold', which are checkpoint IDs in reality)
        instead of the average over all folds.
        - Most importantly, the Trainer implements a partial fit by default, i.e. calling fit() a second time
        continues from the current state instead of starting over.
    n_checkpoints: int
        The number of checkpoints. At each checkpoint, the Trainer is fitted and the metrics are logged to the
        optuna Trial, which may be pruned. If your trainer is optimized using a number of epochs `n_epochs`,
        note that the total training budget will be `n_checkpoints` times `n_epochs`
    optuna_study_kwargs : Optional[dict]
        Parameters for optuna.create_study().
    optuna_optimize_kwargs : Optional[dict]
        Parameters for study.optimize().
    """
    early_stopping: bool = False
    n_checkpoints: int = 0
    study_kwargs: Optional[dict] = None
    optimize_kwargs: Optional[dict] = None

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @classmethod
    def from_ml_collections(cls, config_optuna: config_dict.ConfigDict):
        early_stopping = config_optuna.get("early_stopping") or False
        n_checkpoints = config_optuna.get("early_stopping") or 0
        study_kwargs = config_optuna.get("study_kwargs") or None
        optimize_kwargs = config_optuna.get("optimize_kwargs") or None
        return cls(
            early_stopping=early_stopping,
            n_checkpoints=n_checkpoints,
            study_kwargs=study_kwargs,
            optimize_kwargs=optimize_kwargs
        )



@dataclasses.dataclass
class StBenchmarkConfig(_BaseConfig):
    """Full configuration for running an experiment with meow.

    Parameters
    ----------
    env: Dict[str, str]
        Dictionary containing environment variables to be set
    base_output_dir: str
        Path to store outputs.
        * base_output_dir / experiments_outputs / experiment_name:
            contains saved configs, transforms, models, predictions etc.

        * base_output_dir / experiments_summary / summary_{experiment_name}.json:
            .json file with metrics and paths to saved models/data

        * base_output_dir / mlflow: contains mlflow logs for all experiments
    mlflow_tracking_uri: str
        URI to store mlflow logs. If empty, base_output_dir / mlflow is used, using file store.
        Note that this parameter allows you to store mlflow logs via a remote server.
    experiment: :class:`meow_config.core.ExperimentConfig`
        Experiment configuration
    data: :class:`meow_config.core.DataConfig`
        Data configuration
    transform: :class:`meow_config.core.TransformConfig`
        Data transformation configuration.
    trainer: :class:`meow_config.core.TrainerConfig`
        Trainer configuration
    model_name: str, optional
        String identifying the model that is trained (e.g., Chowder, DeepMIL, Omics2Pheno001).
        By default, it is set to "none".
    model_description: str, optional
        Optional description about the model.
    """

    env: EnvironmentVariables = None
    base_output_dir: str = ""
    mlflow_tracking_uri: str = ""
    experiment: ExperimentConfig = None
    data: DataConfig = None
    transform: TransformConfig = None
    trainer: TrainerConfig = None
    model_name: str = "none"
    model_description: str = ""
    optuna: OptunaConfig = None

    def __post_init__(self):
        # after init, make sure base_output_dir is an absolute path
        self.base_output_dir = str(pathlib.Path(self.base_output_dir).resolve())
        if self.mlflow_tracking_uri == "":
            self.mlflow_tracking_uri = self.base_output_dir + "/mlflow"

    def __repr__(self):
        return _custom_repr(self)

    def __str__(self) -> str:
        return _custom_str(self)

    @classmethod
    def from_ml_collections(cls, config: config_dict.ConfigDict):
        config_env = config.get("env") or {}
        config_optuna = config.get("optuna") or {}
        model_name = config.get("model_name") or "none"
        model_description = config.get("model_description") or ""
        return cls(
            env=config_env,
            base_output_dir=str(config.base_output_dir),
            mlflow_tracking_uri=str(config.get('mlflow_tracking_uri', "")),
            experiment=ExperimentConfig.from_ml_collections(config.experiment),
            data=DataConfig.from_ml_collections(config.data),
            transform=TransformConfig.from_ml_collections(config.get("transform")),
            trainer=TrainerConfig.from_ml_collections(config.trainer),
            model_name=model_name,
            model_description=model_description,
            optuna=config_optuna,
        )
