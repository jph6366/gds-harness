#!/usr/bin/env python3

import os

def get_base_dir():
    """
    Cleanly initializes and returns the base directory for the new project's cache,
    checkpoints, and dataset shards. Checks for a custom environment variable first,
    defaulting to ~/.cache/slm_agent_exp.
    """
    base_dir = os.environ.get(
        "CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "gds_cache_dir")
    )
    os.makedirs(base_dir, exist_ok=True)
    return base_dir
