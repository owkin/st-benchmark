import hydra
from st_benchmark.core.experiment.run_experiments_from_script import run_experiments_from_script
from ml_collections import config_dict
from omegaconf import DictConfig, OmegaConf


OmegaConf.register_new_resolver("oc.eval", eval)


def convert_omega_to_ml_collections(cfg: DictConfig) -> config_dict.ConfigDict:
    """
    Convert an OmegaConf DictConfig to an ml_collections ConfigDict.
    This function is carefully designed to resolve most of the Hydra/OmegaConf
    interpolations, but leaves the fields that st-benchmark's own instantiator
    needs to process as untouched strings.
    """
    # Temporarily "hide" the st_benchmark-specific _target_ fields from the resolver.
    # We do this by renaming the key. OmegaConf's resolver only acts on
    # values, not keys.
    OmegaConf.set_struct(cfg, False)
    if "data" in cfg and "labels_loading" in cfg.data:
        for loader in cfg.data.labels_loading.values():
            if "_target_" in loader:
                loader["__meow_target__"] = loader.pop("_target_")
    if "data" in cfg and "modalities_loading" in cfg.data:
        for loader in cfg.data.modalities_loading.values():
            if "_target_" in loader:
                loader["__meow_target__"] = loader.pop("_target_")
    OmegaConf.set_struct(cfg, True)

    # Now, resolve all the *other* interpolations (like ${indication})
    OmegaConf.resolve(cfg)

    # Convert the partially-resolved config to a primitive dict/list container
    primitive_cfg = OmegaConf.to_container(cfg, resolve=False)

    # "un-hide" the MEOW target fields by renaming the keys back
    def restore_target_keys(cfg_dict):
        if isinstance(cfg_dict, dict):
            for key, value in list(cfg_dict.items()):
                if key == "__meow_target__":
                    cfg_dict["_target_"] = cfg_dict.pop(key)
                else:
                    restore_target_keys(value)
        elif isinstance(cfg_dict, list):
            for item in cfg_dict:
                restore_target_keys(item)

    restore_target_keys(primitive_cfg)

    return config_dict.ConfigDict(primitive_cfg)


@hydra.main(
    version_base=None, config_path="experiment_configs", config_name="main_config"
)
def run_experiments(cfg: DictConfig) -> None:
    """
    Run experiments using a Hydra config.
    This function acts as a bridge:
    1. Hydra builds the configuration from YAML files.
    2. The configuration is carefully converted to the ml_collections format.
    3. The configuration is passed to the existing st-benchmark experiment runner.
    """
    st_benchmark_config = convert_omega_to_ml_collections(cfg)
    print(st_benchmark_config)
    run_experiments_from_script(st_benchmark_config)


if __name__ == "__main__":
    run_experiments()
