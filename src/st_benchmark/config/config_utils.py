"""Utils for handling configurations."""

import functools
import hashlib
import importlib
import uuid
import collections
import dataclasses
from inspect import isfunction
from collections.abc import MutableMapping
from copy import deepcopy
from datetime import datetime
from typing import Any, Callable, Dict, Union
from ml_collections import config_dict



def _get_and_pop(config, key):
    val = None
    if key in config:
        val = config[key]
        del config[key]
    return val


def get_config_dict_copy(config: config_dict.ConfigDict):
    """Return an editable copy of an ml_collections configuration dictionary."""
    return config_dict.ConfigDict(deepcopy(config)).unlock()


def load_module(module_path: Union[str, Any]) -> Callable:
    """Load a module from its string representation."""
    if isinstance(module_path, str):
        module_name, class_name = module_path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), class_name)
    return module_path


def instantiate(config: config_dict.ConfigDict, force_partial: bool = False) -> Any:
    """Process config entries that contain _target_ and _partial_ options."""
    if not isinstance(config, config_dict.ConfigDict):
        return config
    config = get_config_dict_copy(config)

    skip = config.get("_skip_instantiate_")
    if skip:
        return config

    target = _get_and_pop(config, "_target_")
    target = load_module(target)
    partial = _get_and_pop(config, "_partial_") or force_partial

    for key in config:
        val = instantiate(config[key])
        del config[key]
        config[key] = val

    if target:
        if not partial:  # pylint: disable=R1705
            return target(**config)
        else:
            return functools.partial(target, **config)
    return config


def get_timestamp_str():
    """Get a string containing current timestamp."""
    now = datetime.now()
    date_time = now.strftime("%Y-%m-%d_%H-%M-%S")
    timestamp = date_time
    return timestamp


def get_readable_id(obj):
    """Create a more readable id combining a timestamp and a 8-character hash."""
    long_id = get_unique_id(obj)
    timestamp = get_timestamp_str()
    short_id = f"timestamp_{timestamp}_hash_{long_id[:8]}"
    return short_id


def get_obj_hash(obj):
    """Return a hash from str(obj)."""
    obj_str = str(obj)
    obj_hash = hashlib.md5(obj_str.encode()).hexdigest()
    return obj_hash


def get_unique_id(obj):
    """Get a unique id for an object."""
    # id() is guaranteed to be unique among simultaneously existing objects (uses memory address).
    # uuid4() is an universal id, but there might be issues if called simultaneously in different processes.
    # This function combines id(), uuid4(), and a timestamp in a single ID, and hashes it.
    timestamp = datetime.timestamp(datetime.now())
    timestamp = str(timestamp).replace(".", "")
    str_id = timestamp + str(id(obj)) + uuid.uuid4().hex
    str_id = hashlib.md5(str_id.encode()).hexdigest()
    return str_id


def config2flat_dict(config: MutableMapping, parent_key="", sep=".") -> collections.OrderedDict:
    """Convert a nested dictionary or a st-benchmark configuration object to a flat dictionary.

    Parameters
    ----------
    config: dictionary or dataclass
        Possibly nested dictionary or dataclass (as st-benchmark config objects) to be flattened.
    parent_key: str
        String used as a prefix for all keys in the ouput dictionary.
    sep: str, default = "."
        Separator used to concatenate keys from different levels.

    Output
    ------
    OrderedDict mapping strings to config values.

    Example
    -------
    >>> import functools
    >>> from st_benchmark.config.config_utils import config2flat_dict
    >>> config = {
    >>>    "param1": 5,
    >>>    "param2": {
    >>>        "my_function": functools.partial(lambda x, y: x+y, x=10),
    >>>        "another_value": 10,
    >>>        100: 100,  # all keys are converted to string in the output
    >>>    }
    >>> }
    >>> print(config2flat_dict(config))
    >>> # output:
    >>> # {'param1': 5, 'param2.my_function._target_': '__main__.<lambda>',
    >>> # 'param2.my_function._partial_': True, 'param2.my_function._args_': (),
    >>> # 'param2.my_function.x': 10, 'param2.another_value': 10, 'param2.100': 100}

    """
    items = []
    if dataclasses.is_dataclass(config):
        config = dataclasses.asdict(config)

    for k, v in config.items():
        new_key = parent_key + sep + str(k) if parent_key else str(k)
        if isinstance(v, (MutableMapping, config_dict.ConfigDict)):
            items.extend(config2flat_dict(v, new_key, sep=sep).items())
        elif isinstance(v, functools.partial):
            func = v.func
            args = v.args
            kwargs = v.keywords
            func_name = f"{func.__module__}.{func.__name__}"
            items.append((new_key + sep + "_target_", func_name))
            items.append((new_key + sep + "_partial_", True))
            items.append((new_key + sep + "_args_", args))
            items.extend(config2flat_dict(kwargs, new_key, sep=sep).items())
        elif isfunction(v):
            func = v
            func_name = f"{func.__module__}.{func.__name__}"
            items.append((new_key + sep + "_function_", func_name))
        else:
            items.append((new_key, v))
    return collections.OrderedDict(sorted(items))
