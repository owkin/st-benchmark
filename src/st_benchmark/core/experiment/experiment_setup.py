"""Utilities to setup experiment (output files, folders etc.)."""

import json
import os
import pathlib
from enum import Enum
from typing import Dict, NamedTuple

import filelock
import mlflow
import pandas
from loguru import logger
from ml_collections import config_dict

from st_benchmark.config import core as config_core
from st_benchmark.config.config_utils import config2flat_dict, get_obj_hash, get_timestamp_str


class ExperimentInfo(NamedTuple):
    """Information about current experiment, such as output files and directories.

    Parameters
    ----------
    experiment_and_sweep_name: str
        String identifying the experiment and sweep
    output_dir: pathlib.Path
        Path to store outputs from current experiment (and sweep)
    summary_dir: pathlib.Path
        Path to store .json summary files
    config_obj_file: pathlib.Path
        Path to store configuration .pickle file
    config_text_file: pathlib.Path
        Path to store configuration .txt file
    config_json_file: pathlib.Path
        Path to store configuration .json file
    df_metrics_file: pathlib.Path
        Path to metrics output
    metadata_file: pathlib.Path
        Path to store experiment metadata .json file (containing config_hash, finished_experiment, run_name)
    lock_file: pathlib.Path
        Path to file used to define a lock (for multiprocessing)
    timestamp: str
        Timestamp showing when the experiment started
    config_hash: str
        Hash of experiment configuration, see :attr:`st_benchmark.config.core.StBenchmarkConfig.context_hash`
    run_name: str
        Unique id for each run. Used to create unique runs in mlflow.
    sweep_name: str
        Sweep name: defines the condition on which the experiment is run.
    """

    experiment_and_sweep_name: str
    output_dir: pathlib.Path
    summary_dir: pathlib.Path
    summary_file: pathlib.Path
    config_obj_file: pathlib.Path
    config_text_file: pathlib.Path
    config_json_file: pathlib.Path
    df_metrics_file: pathlib.Path
    metadata_file: pathlib.Path
    metadata_dict: Dict[str, str]
    lock_file: pathlib.Path
    timestamp: str
    config_hash: str
    run_name: str
    sweep_name: str


def log_params_from_dict(config: config_core.StBenchmarkConfig):
    """Log parameters in mlflow.

    Parameters
    ----------
    config: config_core.StBenchmarkConfig
        Full configuration object.
    """
    params = config2flat_dict(config_dict.FrozenConfigDict(config.to_dict()))
    for param_name, element in params.items():
        mlflow.log_param(param_name, element)


def setup_experiment_info(config: config_core.StBenchmarkConfig, run_name: str, sweep_name: str) -> ExperimentInfo:
    """Setup output files and directories, load information from previous runs.

    Parameters
    ----------
    config: config_core.StBenchmarkConfig
        Full configuration object.
    run_name: str
         Unique id for current run.
    sweep_name: str
        Sweep name: defines the condition on which the experiment is run.

    Returns
    -------
    experiment_info: ExperimentInfo
    """
    # set default run_name
    timestamp = get_timestamp_str()
    config_hash = get_obj_hash(config)
    run_name = run_name or f"timestamp_{timestamp}_hash_{config_hash}"

    # experiment + sweep name
    if sweep_name is not None:
        experiment_and_sweep_name = f"{config.experiment.experiment_name}_sweep_{sweep_name}"
    else:
        sweep_name = ""
        experiment_and_sweep_name = config.experiment.experiment_name

    # Create id &  setup directories/files
    output_dir = pathlib.Path(config.base_output_dir) / experiment_and_sweep_name
    summary_dir = pathlib.Path(config.base_output_dir)
    summary_file = pathlib.Path(summary_dir / f"summary_{experiment_and_sweep_name}.json")
    config_obj_file = output_dir / "config.pickle"
    config_text_file = output_dir / "config.txt"
    config_json_file = output_dir / "config.json"
    metadata_file = output_dir / "metadata.json"
    df_metrics_file = output_dir / "metrics.csv"

    # Create directories if they do not exist
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Setup logger
    logger.add(output_dir / "info.log", backtrace=True, diagnose=True)  # Caution, may leak sensitive data in prod

    # Setup lock file (used to avoid simultaneous writing to summary files)
    lock_file = summary_dir / "index.json.lock"
    if not lock_file.is_file():
        logger.info(f"Creating lock file: {lock_file}")
        with open(lock_file, "w") as ff:
            pass

    metadata_dict = {}
    if metadata_file.is_file():
        with open(metadata_file, "r") as ff:
            metadata_dict = json.load(ff)

    experiment_info = ExperimentInfo(
        experiment_and_sweep_name=experiment_and_sweep_name,
        output_dir=output_dir,
        summary_dir=summary_dir,
        summary_file=summary_file,
        config_obj_file=config_obj_file,
        config_text_file=config_text_file,
        config_json_file=config_json_file,
        df_metrics_file=df_metrics_file,
        metadata_file=metadata_file,
        metadata_dict=metadata_dict,
        lock_file=lock_file,
        timestamp=timestamp,
        config_hash=config_hash,
        run_name=run_name,
        sweep_name=sweep_name,
    )

    return experiment_info


def check_experiment_status(config_context_hash: str, metadata_dict: Dict[str, str]) -> bool:
    """Check whether an experiment must be run, and whether previous files should be
    deleted.

    Parameters
    ----------
    config_context_hash: str
        Hash of current experiment config, see :attr:`st_benchmark.config.core.StBenchmarkConfig.context_hash`
    metadata_dict: Dict[str, str]
        Dictionary containing information from previous run: config hash, config_hash, and finished_experiment.

    Returns
    -------
    must_run_experiment: bool
        If False, it means the previous experiment has been completed with the same configuration, which
        indicates that we do not need to run it again.
    must_delete_previous_files: bool
        If True, it means that we are re-running an experiment with the same experiment_name as a previous one,
        but with different configuration, so that previously generated output files must be deleted.
    """

    class _ExperimentStatus(Enum):
        NOT_STARTED = 0  # config.experiment.experiment_name never launched
        # experiment_name was previously launched (but not finished) with the same config, but not finished
        INCOMPLETE_SAME_CONFIG = 1
        # experiment was previously launched (but not finished), but current config is different
        INCOMPLETE_NEW_CONFIG = 2
        # experiment_name was previously launched (and finished) with the same config, but not finished
        COMPLETE_SAME_CONFIG = 3
        # experiment was previously launched (and finished), but current config is different
        COMPLETE_NEW_CONFIG = 4

    current_config_hash = config_context_hash
    if metadata_dict == {}:
        # If first execution of the experiment
        experiment_status = _ExperimentStatus.NOT_STARTED
        logger.warning("Experiment status: NOT_PREVIOUSLY_STARTED (first run)")
    else:
        previous_config_hash = metadata_dict["config_hash"]
        # Same config
        if previous_config_hash == current_config_hash:
            # Finished
            if metadata_dict["finished_experiment"]:
                experiment_status = _ExperimentStatus.COMPLETE_SAME_CONFIG
                logger.warning("Experiment status: COMPLETE_SAME_CONFIG")
            # Not finished
            else:
                experiment_status = _ExperimentStatus.INCOMPLETE_SAME_CONFIG
                logger.warning("Experiment status: INCOMPLETE_SAME_CONFIG")
        # New config
        else:  # pylint: disable=else-if-used
            # Finished
            if metadata_dict["finished_experiment"]:
                experiment_status = _ExperimentStatus.COMPLETE_NEW_CONFIG  # pylint: disable=R0204
                logger.warning("Experiment status: COMPLETE_NEW_CONFIG")
            # Not finished
            else:
                experiment_status = _ExperimentStatus.INCOMPLETE_NEW_CONFIG
                logger.warning("Experiment status: INCOMPLETE_NEW_CONFIG")

    # [!!!] Decide whether to run the experiment
    # - If there is no metadata, RUN
    # - If there is metadata, RUN IF:
    #      - config hash is different
    #      - OR experiment is incomplete
    #      - OR flags["force_run"] is true
    must_run_experiment = (
        (experiment_status == _ExperimentStatus.NOT_STARTED)  # pylint: disable=R1714
        or (experiment_status == _ExperimentStatus.INCOMPLETE_NEW_CONFIG)
        or (experiment_status == _ExperimentStatus.INCOMPLETE_SAME_CONFIG)
        or (experiment_status == _ExperimentStatus.COMPLETE_NEW_CONFIG)
    )
    assert (not must_run_experiment) == (experiment_status == _ExperimentStatus.COMPLETE_SAME_CONFIG)

    must_delete_previous_files = experiment_status in {
        _ExperimentStatus.INCOMPLETE_NEW_CONFIG,
        _ExperimentStatus.COMPLETE_NEW_CONFIG,
    }
    return must_run_experiment, must_delete_previous_files


def set_environment_variables(config: config_core.StBenchmarkConfig):
    """Set variables in os.environ."""
    if config.env is not None:
        logger.info("Setting up environment variables...")
        for var in config.env:
            os.environ[var] = str(config.env[var])
            logger.info(f"    {var} = {os.environ[var]}")


def save_summary_file(
    experiment_info: ExperimentInfo,
    df_metrics: pandas.DataFrame,
    flags: config_core.ExperimentFlags,
    runtime_info: Dict[str, str],
    metadata_dict: Dict[str, str],
):
    """Save .json summary file, containing metrics and pointers to config and outputs.

    Parameters
    ----------
    experiment_info: ExperimentInfo
        Information about current experiment, such as output files and directories
    df_metrics: pandas.DataFrame
        Metrics computed after training. Follows the format:
                metric  fold_id   value
            0       auc        0    0.8
            1  accuracy        0    0.9
    flags: config_core.ExperimentFlags
        Experiment flags.
    runtime_info: Dict[str, str]
        Dictionary such that runtime_info["finished"] is True if the experiment finished successfully
    metadata_dict: Dict[str, str]
        Dictionary containing information from current run: config hash, config_hash, and finished_experiment.
    """
    # format metrics dict
    metrics_dict = {}
    for metric_name in df_metrics.metric.unique():
        metrics_dict[metric_name] = []
        df_aux = df_metrics[df_metrics.metric == metric_name]
        for fold_id in df_metrics.fold_id.unique():
            metrics_dict[metric_name].append(
                {
                    "fold_id": int(fold_id),
                    "value": float(df_aux[df_aux.fold_id == fold_id]["value"].item()),
                }
            )

    lock = filelock.FileLock(experiment_info.lock_file)
    with lock:
        if experiment_info.summary_file.is_file():
            with open(experiment_info.summary_file, "r") as ff:
                summary = json.load(ff)
        else:
            summary = {}

        if experiment_info.experiment_and_sweep_name not in summary:
            summary[experiment_info.experiment_and_sweep_name] = {}

        summary[experiment_info.experiment_and_sweep_name] = dict(
            output_dir=str(experiment_info.output_dir),
            metrics=metrics_dict,
            config_obj_file=str(experiment_info.config_obj_file),
            config_text_file=str(experiment_info.config_text_file),
            comments=flags.comments,
            run_name=experiment_info.run_name,
            sweep_name=experiment_info.sweep_name,
            timestamp=experiment_info.timestamp,
            config_hash=experiment_info.config_hash,
        )

        with open(experiment_info.summary_file, "w") as ff:
            json.dump(summary, ff, sort_keys=True, indent=4, separators=(",", ": "))
            logger.info(f"Saved summary file {str(experiment_info.summary_file)}")

    #
    # Update & save metadata
    #
    metadata_dict.update(
        {
            "finished_experiment": runtime_info["finished"],
        }
    )
    with open(experiment_info.metadata_file, "w") as ff:
        json.dump(metadata_dict, ff, sort_keys=True, indent=4, separators=(",", ": "))
