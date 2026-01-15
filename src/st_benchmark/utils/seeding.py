"""Utils for defining seeds for pseudo-random generation."""

import random
import warnings
from typing import Optional

import numpy as np
import torch

_seed = None  # pylint: disable=C0103
_flag_deterministic = torch.backends.cudnn.deterministic  # pylint: disable=C0103
_flag_cudnn_benchmark = torch.backends.cudnn.benchmark  # pylint: disable=C0103
NP_MAX = np.iinfo(np.uint32).max
MAX_SEED = NP_MAX + 1  # 2**32, the actual seed should be in [0, MAX_SEED - 1] for uint32


def get_new_seed(seed_sequence: np.random.SeedSequence) -> np.uint32:
    """Generate a new seed from a numpy SeedSequence."""
    seq = seed_sequence.spawn(1)[0]
    return seq.generate_state(1, dtype=np.uint32)[0]


def set_determinism(
    seed: Optional[int] = NP_MAX,
    use_deterministic_algorithms: Optional[bool] = None,
) -> None:
    """Set random seed for modules to enable or disable deterministic training.

    Parameters
    ----------
    seed: int
        the random seed to use, default is np.iinfo(np.int32).max.
        It is recommended to set a large seed, i.e. a number that has a good balance
        of 0 and 1 bits. Avoid having many 0 bits in the seed.
        if set to None, will disable deterministic training.
    use_deterministic_algorithms: bool
        Set whether PyTorch operations must use "deterministic" algorithms.

    Notes
    -----
        This function will not affect the randomizable objects in :py:class:`monai.transforms.Randomizable`, which
        have independent random states. For those objects, the ``set_random_state()`` method should be used to
        ensure the deterministic behavior (alternatively, :py:class:`monai.data.DataLoader` by default sets the seeds
        according to the global random state, please see also: :py:class:`monai.data.utils.worker_init_fn` and
        :py:class:`monai.data.utils.set_rnd`).
    """
    if seed is None:
        # cast to 32 bit seed for CUDA
        seed_ = torch.default_generator.seed() % MAX_SEED
        torch.manual_seed(seed_)
    else:
        seed = int(seed) % MAX_SEED
        torch.manual_seed(seed)

    global _seed  # pylint: disable=global-statement,invalid-name
    _seed = seed
    random.seed(seed)
    np.random.seed(seed)

    if torch.backends.flags_frozen():
        warnings.warn("PyTorch global flag support of backends is disabled, enable it to set global `cudnn` flags.")
        torch.backends.__allow_nonbracketed_mutation_flag = True  # pylint: disable=protected-access

    if seed is not None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:  # restore the original flags
        torch.backends.cudnn.deterministic = _flag_deterministic
        torch.backends.cudnn.benchmark = _flag_cudnn_benchmark
    if use_deterministic_algorithms is not None:
        if hasattr(torch, "use_deterministic_algorithms"):  # `use_deterministic_algorithms` is new in torch 1.8.0
            torch.use_deterministic_algorithms(use_deterministic_algorithms)
        elif hasattr(torch, "set_deterministic"):  # `set_deterministic` is new in torch 1.7.0
            torch.set_deterministic(use_deterministic_algorithms)  # type: ignore
        else:
            warnings.warn("use_deterministic_algorithms=True, but PyTorch version is too old to set the mode.")
