"""Nested cross validation meta-trainer."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from loguru import logger
from ml_collections import config_dict

from st_benchmark.core.data.multidataset import MultiDataset, MultiDatasetSplit
from st_benchmark.core.experiment.run_experiments import run_experiments
from st_benchmark.core.base import base_trainer
from st_benchmark.config.config_management import config_from_partial, update_config
from st_benchmark.core.experiment.pipeline import fit_trainer, train_transforms
from st_benchmark.config.core import StBenchmarkConfig, ExperimentFlags


class NestedCVMetaTrainer(base_trainer.BaseTrainer):
    """Nested cross validation meta-trainer with optuna it first trials (inner cross vals)
    optimized by optuna or with grid, then retrains the best model on entire
    train_val_set."""

    def __init__(
        self,
        *,
        inner_config: config_dict.ConfigDict,
        is_nested: bool,  # pylint: disable=unused-argument
        metric: str,
    ):
        """Nested cross validation meta-trainer with ray.

        Args:
            inner_config config_dict.ConfigDict):
                st-benchmark config for trials, including baseline params for trainer
            is_nested (bool):
                argument just to determine of a trainer is from this class without
                explicitly calling the class (to avoid circular imports in the code)
            metric (str):
                metric to optimize to choose the best config if we use ray (sweep or search)
        """
        base_trainer.BaseTrainer.__init__(self)
        self.trial_baseline_config = copy.deepcopy(inner_config)

        # init best model attributes
        self.best_trainer = None
        self.best_config = None

        self.metric = metric

    def fit(  # pylint: disable=too-many-branches,too-many-statements
        self,
        train_dataset: MultiDatasetSplit,
        val_dataset: MultiDatasetSplit,
        fold_id: int | str,
    ) -> NestedCVMetaTrainer:
        """Runs grid search, then train best model.

        Args:
            train_dataset (MultiDatasetSplit): train+val from outer split
            val_dataset (MultiDatasetSplit): test set from outer split
            fold_id (Union[int, str]): outer loop fold id for log lisibility

        Returns:
            NestedCVMetaTrainer: self

        Raises:
        """
        logger.info(f"[Outer fold {fold_id}] - Fitting")
        # rename datasets for the present case of nested experiment
        train_val_dataset = train_dataset
        test_dataset = val_dataset
        del (train_dataset, val_dataset)
        self.fold_id = fold_id  # pylint: disable=attribute-defined-outside-init

        train_val_dataset_copy = copy.deepcopy(train_val_dataset)
        config = copy.deepcopy(self.trial_baseline_config)

        # UPDATING INNER CONFIG
        config, ray_resources, ray_hp_config = self.update_nested_config(config, fold_id, train_val_dataset_copy)

        # Modifying experiment flags to have a nested mlflow run
        experiment_flags = ExperimentFlags(nested_run=True)

        _, results = run_experiments(
            config,
            ray_resources=ray_resources,
            ray_hp_config=ray_hp_config,
            experiment_flags=experiment_flags,
        )
        train_val_dataset._transform = train_val_dataset_copy._transform  # pylint: disable=protected-access
        del train_val_dataset_copy

        # extract the best config
        if ray_hp_config is not None:
            best_result = results.get_best_result(metric=self.metric, mode="max")
            best_params = best_result.config
            self.best_config = update_config(config, best_params)

        else:
            self.best_config = config

        if isinstance(self.best_config, config_dict.ConfigDict):
            # pylint: disable-next=R0204
            self.best_config = config_dict.FrozenConfigDict(self.best_config)
            # pylint: disable-next=R0204
            self.best_config = StBenchmarkConfig.from_ml_collections(self.best_config)

        # TRAINING THE BEST MODEL
        transforms = train_transforms(
            config_transform=self.best_config.transform,
            train_datasets=[train_val_dataset],
        )

        best_model_output_dir = Path(self.best_config.base_output_dir + "/best_model")
        best_model_output_dir.mkdir(exist_ok=True, parents=True)

        self.best_trainer, _ = fit_trainer(
            config_trainer=self.best_config.trainer,
            train_dataset=train_val_dataset,
            val_dataset=test_dataset,
            fold_id=f"{fold_id}_best_model",
            # we use the transform trained in outer loop (TODO: solve transform issue):
            transform=transforms[0],  # pylint: disable=protected-access
            seed=self.best_config.experiment.seed,
            output_dir=best_model_output_dir,
            save_trainer=self.best_config.experiment.save_trainer,
            force_run=True,
            config_context_hash=self.best_config.context_hash,
        )

        return self

    def evaluate(
        self,
        train_dataset: MultiDatasetSplit | None = None,
        val_dataset: MultiDatasetSplit | None = None,
        fold_id: int | str | None = None,
    ) -> dict[str, float]:
        return self.best_trainer.evaluate(train_dataset, val_dataset, fold_id)

    def predict(self, dataset: MultiDatasetSplit) -> dict[str, np.ndarray]:
        return self.best_trainer.predict(dataset)

    def update_nested_config(self, config, fold_id: int, new_dataset: MultiDataset):
        config = config.to_dict()  # unfreeze the config and use a dict

        # Update experiment name
        name_outer_fold = "/" + config["experiment"]["experiment_name"] + f"/outputs_{fold_id}"
        config["base_output_dir"] += name_outer_fold
        config["experiment"]["experiment_name"] = ""

        # Update seeds - TODO
        # config.seed_level += 1
        if isinstance(config["experiment"]["seed"], tuple):  # weird
            logger.warning("Experiment seed is a tuple, only the first element will be used.")
            config["experiment"]["seed"] = config["experiment"]["seed"][0]
        master_seedsequence = np.random.SeedSequence(config["experiment"]["seed"])
        config = update_seeds_norecursive(config, master_seedsequence)

        # Update the splitter & reconfigure the elements which are modified by the ray search space update

        config["trainer"] = config_from_partial(config["trainer"])
        config["transform"]["train_transform_fn"] = config_from_partial(config["transform"]["train_transform_fn"])

        config["experiment"]["data_split_method"] = config_dict.ConfigDict(
            {
                "_target_": adapted_splitter,
                "_partial_": True,
                "splitter": config_from_partial(config["experiment"]["data_split_method"]),
                # to modify to get the method with fixed arguments?
                "indices": new_dataset.indices,  # to modify to getthe real indexes
            }
        )

        config = config_dict.ConfigDict(config)

        ray_config = getattr(config, "ray_config", None)

        ray_hp_config = getattr(ray_config, "ray_hp_config", None)
        ray_resources = getattr(ray_config, "ray_resources", None)

        return config, ray_resources, ray_hp_config


def update_seeds(dict_config: dict, seed_sequence: np.random.SeedSequence):
    """
    Update all keys named "seed" in a nested dictionary with new values from the seed sequence.

    Parameters:
    - d: dict, the input dictionary which can be nested.
    - seed_sequence: numpy.random.SeedSequence, the seed sequence to generate new seed values.

    Returns:
    - Updated dictionary with new seed values.
    """
    for key, value in dict_config.items():
        if key == "seed":
            dict_config[key] = seed_sequence.generate_state(1)[0]
        elif isinstance(value, dict):
            update_seeds(value, seed_sequence)
    return dict_config


def update_seeds_norecursive(dict_config: dict, seed_sequence: np.random.SeedSequence):
    """
    Update all keys named "seed" in a nested dictionary with new values from the seed sequence.

    Parameters:
    - dict_config: dict, the input dictionary which can be nested.
    - seed_sequence: numpy.random.SeedSequence, the seed sequence to generate new seed values.

    Returns:
    - Updated dictionary with new seed values.
    """
    stack = [dict_config]
    count = 0
    while stack:
        current_dict = stack.pop()
        for key, value in current_dict.items():
            if key == "seed":
                count += 1
            elif isinstance(value, dict):
                stack.append(value)

    new_seeds = seed_sequence.generate_state(count)
    stack = [dict_config]
    while stack:
        current_dict = stack.pop()
        for key, value in current_dict.items():
            if key == "seed":
                current_dict[key] = new_seeds[0]
                if len(new_seeds) > 1:
                    new_seeds = new_seeds[1:]
            elif isinstance(value, dict):
                stack.append(value)

    return dict_config


def adapted_splitter(full_dataset: MultiDataset, splitter: callable, indices: list[int]):
    """Modify a data_split_method to consider as input only a subset of this dataset.

    Parameters
    ----------
    full_dataset : MultiDataset
    splitter : callable
    indices : list[int]

    Returns
    -------
    callable
    """
    new_dataset = MultiDataset.get_subset(full_dataset, indices)
    return splitter(new_dataset)
