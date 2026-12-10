"""
Build the "good range" used by the shooting report from made NBA free throws:
percentiles of entry angle, depth, left/right, ... and the typical spread of
one NBA shooter (src/report/reference.py).

Usage:
    python scripts/build_shooting_reference.py
Output:
    models/shooting_reference.json   (small, derived statistics only)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.report.reference import REFERENCE_PATH, build_reference  # noqa: E402
from src.common.trajectory import tables_to_trajectories  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()

    trajectories = tables_to_trajectories(pd.read_parquet(args.data_dir / "ft_shots.parquet"),
                                          pd.read_parquet(args.data_dir / "ft_frames.parquet"))
    reference, _ = build_reference(trajectories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference, indent=2))
    print(json.dumps(reference, indent=2))
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
