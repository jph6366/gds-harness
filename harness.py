# /// script
# requires-python = ">=3.12"
# dependencies = [
# "dotenv>=0.9.9",
# "filelock>=4.2.10",
# "huggingface-hub>=2.4.0",
# "llama-cpp-python>=0.3.36",
# "matplotlib>=3.8",
# "mcp>=1.0,<2.0",
# "numpy>=2.5.4",
# "openai>=1.0",
# "pandas>=2.2",
# "pyarrow>=26.0.1",
# "rich>=13.0",
# ]
# ///
#!/usr/bin/env python3

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gds_harness import main


if __name__ == "__main__":
    main()
