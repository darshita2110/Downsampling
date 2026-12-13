"""
CHBS family (Concrete / hard-concrete band selector) - run this algorithm alone.
Settings: algorithms/chbs/config.py; shared protocol: common/config.py.
Results: outputs/<dataset>/chbs/  (+ outputs/<dataset>/all_bands/ reference)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from algorithms.chbs import pipeline  # noqa: E402
from common.pipeline import run_single  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_single(pipeline, "CHBS family: Concrete / hard-concrete band selection"))
