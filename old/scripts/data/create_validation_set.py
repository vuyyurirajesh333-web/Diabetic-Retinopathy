"""
Create or refresh the locked hold-out manifest (outputs/locked_holdout.csv).

Split parameters are defined in configs/splits.yaml and match
scripts/tools/run_locked_evaluation.py (stratified 15%, seed 42).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.bootstrap import setup_project_root

PROJECT_ROOT = setup_project_root()


def _load_split_config() -> dict:
    path = PROJECT_ROOT / "configs" / "splits.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Missing split config: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_holdout_manifest(force: bool = False) -> Path:
    cfg = _load_split_config()
    gf = cfg["grading_fusion"]
    labels_path = PROJECT_ROOT / gf["source_labels"]
    manifest_path = PROJECT_ROOT / gf["holdout"]["manifest"]
    test_size = float(gf["holdout"]["test_size"])
    seed = int(gf["holdout"]["random_state"])
    stratify_col = gf["stratify_column"]

    if manifest_path.exists() and not force:
        print(f"Holdout manifest already exists: {manifest_path}")
        print("Use --force to regenerate (will change locked eval IDs if train.csv changed).")
        return manifest_path

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels CSV: {labels_path}")

    labels_df = pd.read_csv(labels_path)
    if stratify_col not in labels_df.columns or "id_code" not in labels_df.columns:
        raise ValueError(f"Expected columns id_code and {stratify_col} in {labels_path}")

    _, holdout = train_test_split(
        labels_df,
        test_size=test_size,
        random_state=seed,
        stratify=labels_df[stratify_col],
    )
    holdout = holdout[["id_code", stratify_col]].sort_values("id_code").reset_index(drop=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(manifest_path, index=False)
    print(f"Wrote {len(holdout)} hold-out rows to {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create locked hold-out CSV from configs/splits.yaml")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing outputs/locked_holdout.csv",
    )
    args = parser.parse_args()
    create_holdout_manifest(force=args.force)


if __name__ == "__main__":
    main()