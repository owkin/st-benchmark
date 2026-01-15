import pandas as pd
import ray

from st_benchmark.core.experiment.run_experiments import run_experiments


def run_experiments_from_script(config) -> pd.DataFrame:
    if "ray_config" in config.keys():
        ray_resources = config.ray_config.ray_resources
        ray_hp_config = config.ray_config.ray_hp_config
        if ray_resources is not None and "global_resources" in ray_resources.keys():
            ray.init(**(ray_resources["global_resources"].to_dict()))
        else:
            ray.init()
        df_metrics, _ = run_experiments(config, ray_resources, ray_hp_config)
        ray.shutdown()
    else:
        df_metrics, _ = run_experiments(config)

    return df_metrics
