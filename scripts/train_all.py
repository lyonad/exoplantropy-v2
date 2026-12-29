"""Retrain all exoplanet classification models using the current environment."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Training scripts in order of training time (fastest first)
TRAINING_SCRIPTS = [
    "scripts/train_logistic_regression.py",
    "scripts/train_gradient_boosting.py",
    "scripts/train_lightgbm.py",
    "scripts/train_xgboost.py",
    "scripts/train_random_forest.py",
    "scripts/train_catboost.py",
    "scripts/train_mlp.py",
]


def main() -> None:
    print("=" * 70)
    print("TRAINING ALL EXOPLANTROPY-V2 MODELS")
    print("=" * 70)

    project_root = Path(__file__).resolve().parents[1]

    for i, script_path in enumerate(TRAINING_SCRIPTS, 1):
        full_path = project_root / script_path
        model_name = Path(script_path).stem.replace("train_", "")

        print(f"\n[{i}/{len(TRAINING_SCRIPTS)}] Training {model_name.upper()}...")
        print("-" * 70)

        if not full_path.exists():
            print(f"[WARNING] Script not found: {full_path}")
            continue

        try:
            result = subprocess.run(
                [sys.executable, str(full_path)],
                capture_output=True,
                text=True,
                cwd=str(project_root),
            )

            if result.returncode == 0:
                print(f"[OK] {model_name.upper()} trained successfully!")
                if result.stdout:
                    lines = result.stdout.strip().splitlines()
                    for line in lines[-5:]:
                        print(f"  {line}")
            else:
                print(f"[ERROR] {model_name.upper()} training failed!")
                print(f"Error: {result.stderr}")
        except Exception as exc:
            print(f"[ERROR] Error running {model_name}: {exc}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
