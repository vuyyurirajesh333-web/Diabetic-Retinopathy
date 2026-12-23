"""Run every test after training. Steps that need missing files are skipped with a message.

    python scripts/evaluate/run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def together(*commands):
    """Run a few steps at the same time, then show what each printed."""
    jobs = [(c, subprocess.Popen([sys.executable, *c], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for c in commands]
    for c, p in jobs:
        text = p.communicate()[0]
        print("\n>>", " ".join(c[0].split("/")[-1:] + c[1:]), "" if p.returncode == 0 else f"(FAILED, code {p.returncode})")
        print("\n".join(l for l in text.strip().splitlines()[-40:] if "Warning" not in l))


def main():
    t = time.time()
    run = "scripts/evaluate/run_pipeline.py"
    together(["scripts/evaluate/calibrate.py"])
    together([run, "--set", "val", "--shard", "0/2"], [run, "--set", "val", "--shard", "1/2"])
    together(["scripts/evaluate/lesion_limits.py"])
    together([run, "--set", "test", "--shard", "0/2"], [run, "--set", "test", "--shard", "1/2"])
    together(["scripts/evaluate/summarise.py", "--set", "test"], ["scripts/evaluate/ablation.py"],
             ["scripts/evaluate/parts.py", "lesions", "vessels", "landmarks", "quality", "heatmap"])
    together(["scripts/evaluate/unusual.py"])
    together(["scripts/evaluate/edge.py"])
    if (ROOT / "data/raw/messidor/messidor_data.csv").exists():
        together([run, "--set", "messidor", "--shard", "0/2"], [run, "--set", "messidor", "--shard", "1/2"])
        together(["scripts/evaluate/summarise.py", "--set", "messidor"], ["scripts/evaluate/local_limit.py"])
    else:
        print("\nMessidor-2 skipped: data/raw/messidor/messidor_data.csv is not there yet.")
    print(f"\nDone in {(time.time() - t) / 60:.1f} minutes. Results: outputs/evaluation/")


if __name__ == "__main__":
    main()
