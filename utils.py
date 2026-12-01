from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gds_harness.utils import get_base_dir

__all__ = ["get_base_dir"]
