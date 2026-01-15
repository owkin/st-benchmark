"""Provides a function to run a complete experiment given a configuration."""

import json
import shutil
import sys
from typing import Union

import dill
import filelock
import mlflow
import numpy as np
import pandas
from loguru import logger
from ml_collections import config_dict
from ray import train

import st_benchmark
import st_benchmark.utils.debug as debug_utils
from st_benchmark.core.data.multidataset import MultiDataset
from st_benchmark.utils import io as io_utils
from st_benchmark.core.experiment.experiment_setup import (
    check_experiment_status,
    log_params_from_dict,
    set_environment_variables,
    setup_experiment_info,
)
from st_benchmark.utils.io import safe_serialize_json
from st_benchmark.core.experiment.pipeline import (
    fit_trainer,
    load_dataset,
    split_dataset,
    train_transforms,
)
from st_benchmark.utils.seeding import get_new_seed, set_determinism
from st_benchmark.config import core as config_core
from st_benchmark.config.config_utils import config2flat_dict


def run_config(  # pylint: disable=[too-many-statements, too-many-branches, no-value-for-parameter]
    config: Union[config_dict.ConfigDict, config_core.StBenchmarkConfig],
    *,
    flags: Union[config_core.ExperimentFlags, None] = None,
    dataset: Union[MultiDataset, None] = None,
    use_ray: bool = True,
):
    """Run experiment from configuration object.

    * Setup environment: mlflow, output files and folders

    * Load datasets, train transforms and models

    * Save results in config.base_output_dir:

        * config.base_output_dir / experiments_outputs / experiment_name:
            contains saved configs, transforms, models, predictions etc.

        *  config.base_output_dir / mlflow: contains mlflow logs for all experiments


    Notes:
    -----
    `config.base_output_dir / mlflow` is not a mlflow tracking server, but a local directory
    If you prefer to use a mlflow tracking server, add to your config:
    `config.mlflow_tracking_uri = "http://my_tracking_server_uri".`
    For example, to use a local directory:
    `config.mlflow_tracking_uri = "/path/to/mlflow/db/".`

    Parameters
    ----------
    config: ml_collections.config_dict.ConfigDict or config_core.StBenchmarkConfig
        Configuration object.
    flags: config_core.ExperimentFlags, Optional
        Flags to setup experiment execution.
    dataset: MultiDataset
        If not None, use this dataset instead of instantiating based on config.data
        Can be very useful for nested cross validation.
    use_ray: bool, default True
        If True, modify the name of the experiment with unique identifier to avoid saving parallelized
        experiments results in the same directories.
    """
    if isinstance(config, config_dict.ConfigDict):
        config = config_dict.FrozenConfigDict(config)
        config = config_core.StBenchmarkConfig.from_ml_collections(config)  # pylint: disable=redefined-variable-type
    current_config_hash = config.context_hash

    if use_ray:
        # if we use ray, modify the name of the experiment to include the trial hash for parallelisation of tasks
        config.experiment.experiment_name = (
            config.base_output_dir
            + f"/{config.experiment.experiment_name}_results"
            + f"/{config.experiment.experiment_name}_trial_{current_config_hash}"
        )

    if dataset is not None:
        # we keep this modality, it may be interesting in the future
        logger.warning(
            "Running run_experiment with pre-instantiated dataset."
            "The configuration config.data will be set to None, since it is not used."
        )
        config.data = None

    # Warn user if config is not static.
    # A non-static config means that it references objects created during runtime.
    # This is not recommended, as it prevents us from properly veryfing the config hash.
    # Even for non-static configs, st-benchmark tries to create a unique hash, by ignoring
    # the non-static parts of the config.
    # if not config.is_static():
    #    logger.warning(
    #        "\n (!) Config is not static. This means that it references objects created during runtime.\nIt is not"
    #        " recommended to use non-static configs, as it prevents st-benchmark from properly veryfing the config hash.\nFor"
    #        " deciding whether the experiment is skipped, st-benchmark tries to ignore the non-static parts of the config. In"
    #        " case of doubt, set --force_run=True, or try to make your config static.\n"
    #    )

    # initialize df containing output metrics
    df_metrics = pandas.DataFrame.from_dict({"metric": [], "fold_id": [], "value": []})

    # set default flags (nothing)
    flags = flags or config_core.ExperimentFlags()

    # get experiment info (output paths, ids)

    experiment_info = setup_experiment_info(config, run_name=None, sweep_name=None)
    metadata_dict = experiment_info.metadata_dict

    # Determine experiment status

    if not flags.force_run:
        must_run_experiment, must_delete_previous_files = check_experiment_status(current_config_hash, metadata_dict)
    else:
        logger.warning("Running experiment with --force_run=True")
        must_run_experiment, must_delete_previous_files = True, True

    # If necessary, delete previous files
    if must_delete_previous_files:
        logger.warning(
            "Running experiment with new config or --force_run. Cleaning up previously saved files:\n"
            f"{experiment_info.output_dir}, "
            f"{experiment_info.summary_file}."
        )
        if experiment_info.summary_file.exists():
            experiment_info.summary_file.unlink()
        if experiment_info.output_dir.exists():
            logger.remove()
            shutil.rmtree(experiment_info.output_dir)  # delete files, but also the output directory
            experiment_info.output_dir.mkdir()  # re-create output directory for current run
            # Setup logger
            # Caution, may leak sensitive data in prod
            logger.add(experiment_info.output_dir / "info.log", backtrace=True, diagnose=True)
            logger.add(sys.stdout, level="TRACE")
            logger.info("Previously saved files have been removed")

    # Stop if skipping experiment
    if not must_run_experiment:  # pylint: disable=R6103
        logger.warning(
            f"[{experiment_info.experiment_and_sweep_name}] Skipping experiment: previous run was completed, "
            "config hash is the same (status = COMPLETE_SAME_CONFIG)."
        )
        if experiment_info.df_metrics_file.is_file():
            df_metrics = pandas.read_csv(experiment_info.df_metrics_file, index_col=0)  # pylint: disable=R0204
        return df_metrics

    # If running, update metadata dict and save
    metadata_dict.update(
        {
            "finished_experiment": False,
            "config_hash": current_config_hash,
            "run_name": experiment_info.run_name,
        }
    )
    with open(experiment_info.metadata_file, "w") as ff:
        json.dump(metadata_dict, ff, sort_keys=True, indent=4, separators=(",", ": "))

    # Set environment variables
    set_environment_variables(config)

    # get exception class: either catch any exception, or none, according to ST_BENCHMARK_DEBUG_MODE env variable
    exception_class = debug_utils.get_exception_class()
    dict_metrics = None

    try:
        logger.info(f"Saving data at {experiment_info.output_dir}\n")

        if not flags.nested_run:
            #
            # Set up the mlflow log directory
            #
            lock = filelock.FileLock(experiment_info.lock_file)
            with lock:
                mlflow.set_tracking_uri(config.mlflow_tracking_uri)
                mlflow.set_experiment(experiment_info.experiment_and_sweep_name)

        #
        # Save configuration: pickle (for reproducibility), text and json (for readability)
        #
        with experiment_info.config_obj_file.open("wb") as ff:
            dill.dump(config, ff)
            logger.info(f"Saved config object file: {str(experiment_info.config_obj_file)}")
        with experiment_info.config_text_file.open("w") as ff:
            ff.write(str(config))
            logger.info(f"Saved config text file: {str(experiment_info.config_text_file)}")

        config_json_file = safe_serialize_json(config2flat_dict(config), experiment_info.config_json_file)
        logger.info(f"Saved config in readable json format: {str(config_json_file)}")

        #
        # Run training
        #
        with mlflow.start_run(run_name=experiment_info.run_name, nested=flags.nested_run):
            # log parameters to mlflow
            log_params_from_dict(config)

            # >>> begin training
            def _train():
                output_dir = experiment_info.output_dir
                seed_sequence = np.random.SeedSequence(config.experiment.seed)
                # Set global seeds for the libraries that use global seeds
                # they shouldn't be doing that, but... (looking at you pytorch!)
                set_determinism(seed=get_new_seed(seed_sequence))
                # Useful flags to return
                runtime_info = {}
                runtime_info["finished"] = True  # will be set to false in case of exceptions

                if dataset is not None:
                    full_dataset = dataset
                else:
                    full_dataset = load_dataset(config.data, flags.use_dataset_server)

                # Split into train/validation
                train_datasets, validation_datasets = split_dataset(full_dataset, config.experiment.data_split_method)

                # Train transforms
                # NOTE: transforms_for_all_folds can be an instance of
                # st_benchmark.utils.lazylist.LazyList to avoid computing all transforms
                # at once.

                transforms_for_all_folds = train_transforms(
                    config_transform=config.transform,
                    train_datasets=train_datasets,
                )

                # Run cross-validation
                metric_names = []
                fold_ids = []
                metric_values = []
                for ii, (train_dataset, val_dataset) in enumerate(zip(train_datasets, validation_datasets)):
                    current_fold = ii
                    current_output_dir = output_dir / f"outputs_{current_fold}"
                    current_output_dir.mkdir(exist_ok=True, parents=True)

                    # get transform for fold
                    # -> notice that evaluation can be lazy (see LazyList)
                    transform_obj = transforms_for_all_folds[ii]

                    # Save transform
                    if config.experiment.save_transform and (output_dir is not None):
                        transform_fname = current_output_dir / "transform.pickle"
                        transform_fname = transform_obj.save(transform_fname)
                        logger.info(f"[Fold {ii}] Saved transform at: {transform_fname}.")

                    # Fit trainer
                    try:
                        # if issubclass(
                        #    config.trainer.constructor.func,
                        #    st_benchmark.core.nested_crossval_metatrainer.NestedCVMetaTrainer,
                        # ):
                        if "is_nested" in config.trainer.constructor.keywords.keys():
                            # if we are in a nested cross validation,
                            # we need to update the inner config with data information
                            logger.info("Updating inner config with data information")
                            config.trainer.constructor.keywords["inner_config"].data = config_dict.ConfigDict(
                                config.data.to_dict()
                            )

                        trainer_obj, _metrics = fit_trainer(
                            config_trainer=config.trainer,
                            train_dataset=train_dataset,
                            val_dataset=val_dataset,
                            fold_id=current_fold,
                            transform=transform_obj,
                            seed=get_new_seed(seed_sequence),
                            output_dir=current_output_dir,
                            save_trainer=config.experiment.save_trainer,
                            force_run=flags.force_run,
                            config_context_hash=current_config_hash,  # config.context_hash,
                            previous_trainer=None,
                        )

                        metrics = {key: float(val) for key, val in _metrics.items()}

                        # report metrics for early stopping for fold 0
                        # TODO: fix consistent early stopping & makeit more general (all folds?)...
                        if ii == 0 and use_ray:
                            train.report(metrics)

                    except exception_class:  # pylint: disable=overlapping-except
                        # If error, skip current fold and go to next
                        io_utils.log_exception()
                        runtime_info["finished"] = False
                        continue

                    # Store metrics
                    for key, val in metrics.items():
                        metric_names.append(key)
                        fold_ids.append(current_fold)
                        metric_values.append(val)

                    # Postprocessing
                    if config.experiment.postprocessing_fn is not None:
                        postprocessing_fn = config.experiment.postprocessing_fn
                        postprocessing_fn(trainer_obj, train_dataset, val_dataset, current_output_dir, current_fold)

                    # Create dataframe of metrics
                    df_metrics = (
                        pandas.DataFrame.from_dict(
                            {"metric": metric_names, "fold_id": fold_ids, "value": metric_values}
                        )
                        .sort_values(by="metric")
                        .set_index("metric")
                        .reset_index()
                    )

                # Log mean and std metrics
                for metric_str in df_metrics.metric.unique():
                    df_aux = df_metrics[df_metrics.metric == metric_str]
                    logger.info(f"[{metric_str}]cross-validation metrics:\n{df_aux}")
                    mlflow.log_metric(f"{metric_str}_mean", np.mean(df_aux["value"].values))
                    mlflow.log_metric(f"{metric_str}_std", np.std(df_aux["value"].values))

                return df_metrics, runtime_info

            # get dataframe with metrics and info
            df_metrics, _ = _train()
            # <<< end training
        #
        # Store information in summary file and metadata file
        #
        df_metrics.to_csv(experiment_info.df_metrics_file)

        dict_metrics = df_metrics.groupby("metric")["value"].mean().to_dict()

    # in debug mode, no exception is caught
    except exception_class:  # pylint: disable=overlapping-except
        io_utils.log_exception()
        return dict_metrics

    return dict_metrics
