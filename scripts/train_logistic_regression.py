"""Unified Logistic Regression trainer for Exoplantropy-v2."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.training_core import run_single_trainer_cli

if __name__ == "__main__":
    run_single_trainer_cli("logistic_regression")
