import os


def get_base_dir():
    """Create and return the configured cache directory."""
    base_dir = os.environ.get(
        "CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "gds_cache_dir"),
    )
    os.makedirs(base_dir, exist_ok=True)
    return base_dir
