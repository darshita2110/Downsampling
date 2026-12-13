"""
Two-stage unsupervised band selection with deep reinforcement learning - run this algorithm alone.
Settings: algorithms/drl2s/config.py; shared protocol: common/config.py.
Results: outputs/<dataset>/drl2s/  (+ outputs/<dataset>/all_bands/ reference)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from algorithms.drl2s import pipeline  # noqa: E402
from common.pipeline import run_single  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_single(pipeline, "Two-stage unsupervised band selection (SNR pre-filter + Soft Actor-Critic)"))
