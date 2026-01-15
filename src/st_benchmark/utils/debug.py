"""Utils to handle debug mode."""

import os

from loguru import logger


# Fake error class
class FakeError(Exception):
    pass


def get_exception_class():
    """Get exception class according to MEOW_DEBUG_MODE env variable.

    If MEOW_DEBUG_MODE=0, returns FakeError, that catches no exception.
    """
    # Get debug mode
    if "MEOW_DEBUG_MODE" in os.environ:
        meow_debug_mode = os.environ["MEOW_DEBUG_MODE"]
    else:
        meow_debug_mode = "0"

    # Select exception according to debug mode
    if meow_debug_mode == "0":
        exception_class = FakeError  # never caught
    else:
        exception_class = Exception  # used to catch any exception
        logger.warning(
            f"meow: running in no-debug mode (MEOW_DEBUG_MODE={meow_debug_mode}): "
            "exceptions during training will be logged and skipped."
        )
    return exception_class
