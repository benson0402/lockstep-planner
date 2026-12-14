"""CPU tests for the analysis scripts and the paper sources.

Run from the repository root (no GPU, checkpoints, or submodules needed):

    python -m pip install -r tests/requirements.txt
    python -m pytest tests
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = os.path.join(ROOT, "experiments")
if EXPERIMENTS not in sys.path:
    sys.path.insert(0, EXPERIMENTS)
