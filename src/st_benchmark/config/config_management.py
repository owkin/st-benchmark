"""Methods to manage configs in st-benchmark."""

from functools import partial

from ml_collections import ConfigDict


def config_from_partial(f: callable):
    """Extract the configuration from a (potentially nested) partial function."""
    cfg = {"_target_": f.func, "_partial_": True}

    for k, v in f.keywords.items():
        if isinstance(v, partial):
            # Recursively extract config from nested partials
            cfg[k] = config_from_partial(v)
        else:
            cfg[k] = v

    return ConfigDict(cfg)


def update_config(initial_config, new_config):
    """Update config with a new partial config in a recursive way.

    Parameters
    ----------
    initial_config : ConfigDict
        initial config to update
    new_config : ConfigDict
        updated config

    Returns
    -------
    ConfigDict
        Config updated to give optimize_experiment_ray_configured
    """

    def recursive_update(d: dict, u: dict):  # pylint: disable=invalid-name
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                if any(isinstance(sub_v, dict) for sub_v in v.values()):
                    recursive_update(d[k], v)
                else:
                    d[k].update(v)
            else:
                d[k] = v

    # Convert initial_config to a dictionary if it's a ConfigDict
    if isinstance(initial_config, ConfigDict):
        initial_config = initial_config.to_dict()

    # Convert new_config to a dictionary if it's a ConfigDict
    if isinstance(new_config, ConfigDict):
        new_config = new_config.to_dict()

    # Recursively update the initial_config with the new_config
    recursive_update(initial_config, new_config)

    # Convert the updated dictionary back to ConfigDict
    return ConfigDict(initial_config)
