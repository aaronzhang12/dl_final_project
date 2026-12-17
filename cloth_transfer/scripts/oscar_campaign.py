"""Local Python 3.9+ entry point for supervised, resumable Oscar campaigns."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cloth_transfer.orchestration import main


if __name__ == "__main__":
    main()
