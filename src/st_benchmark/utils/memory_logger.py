"""Live memory logging to manage it."""

import os
import subprocess

from loguru import logger


def start_memory_logging(log_file):
    """Start memory logging."""
    # Remove existing memory.log file if it exists
    if os.path.exists(log_file):
        os.remove(log_file)

    logger.info("Starting memory logging.")

    # Start logging memory usage in the background
    return subprocess.Popen(
        ["bash", "-c", f"while true; do free >> {log_file}; sleep 1; done"]
    )


def stop_memory_logging(proc):
    """Stop memeory logging."""
    logger.info("Stopping memory logging.")
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
