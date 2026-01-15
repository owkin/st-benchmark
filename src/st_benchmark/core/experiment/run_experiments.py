from copy import deepcopy

import pandas as pd
from ray import train, tune

from st_benchmark.core.experiment.run_config import run_config
from st_benchmark.config.config_management import update_config


def run_experiments(config, ray_resources=None, ray_hp_config=None, experiment_flags=None):
    """
    Run experiments with or without Ray for hyperparameter tuning.

    If ray_hp_config is None, the function runs a single experiment without Ray hyperparameter tuning.
    If ray_hp_config is not None, the function runs a hyperparameter tuning experiment with Ray.

    Parameters
    ----------
    config : dict
        The configuration dictionary for the experiment.
    ray_resources : dict, optional
        The resources allocation for Ray, by default None.
    ray_hp_config : RayHPConfig, optional
        The hyperparameter configuration for Ray, by default None.
    experiment_flags : ExperimentFlags, optional
        Additional flags for the experiments, by default None.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the metrics from the experiments.
    """
    # breakpoint()

    if ray_hp_config is None:
        # Run a single experiment without Ray hyperparameter tuning
        dict_metrics = run_config(config=config, use_ray=False, flags=experiment_flags)
        df_metrics = pd.DataFrame(dict_metrics, index=[0])
        results = None

    else:
        # Create a copy of the initial configuration
        initial_config = deepcopy(config)

        def update_and_run_config(new_config):
            """
            Update the initial configuration with new configuration from Ray
            and run the experiment.

            Parameters
            ----------
            new_config : dict
                The new configuration from Ray.

            Returns
            -------
            pandas.DataFrame
                The results of the experiment.
            """
            # Update initial configuration with new configuration from Ray
            config = update_config(initial_config, new_config)

            return run_config(config, use_ray=True, flags=experiment_flags)

        if ray_resources is not None:
            # Wrap the experiment function with resource allocation if resources are provided
            run_experiment_ray_with_resources = tune.with_resources(
                update_and_run_config,
                resources=ray_resources["local_resources"].to_dict(),
            )
        else:
            run_experiment_ray_with_resources = update_and_run_config

        # Set up the Ray Tuner for hyperparameter tuning
        # Because we have independent ray_config and config,
        # we cannot have access to the experiment_name when we define the config.
        # TODO: need to improve that
        tuner = tune.Tuner(
            trainable=run_experiment_ray_with_resources,
            param_space=ray_hp_config.search_space.to_dict(),
            tune_config=tune.TuneConfig(**ray_hp_config.tune_config),
            run_config=train.RunConfig(
                name=initial_config.experiment.experiment_name + "_ray",
                storage_path=initial_config.base_output_dir,
                **ray_hp_config.run_config
            ),
        )

        # Execute the hyperparameter tuning
        results = tuner.fit()

        # Convert the results to a DataFrame
        df_metrics = results.get_dataframe()

    return df_metrics, results
