#!/usr/bin/env python3
"""CSV IO-plan generator; both ring sizes use the same implementation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from hammer.technology.sky130.io_plan import main

if __name__ == "__main__":
    main()
