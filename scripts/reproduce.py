"""Rebuild metrics and figures from local inputs; no downloads at runtime."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work/matplotlib"))
sys.path.insert(0, str(ROOT))

from src.supervised import run_supervised
from src.clustering import run_clustering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", "regression", "classification", "clustering"], default="all")
    args = parser.parse_args()
    for task in ["regression", "classification", "clustering"]:
        if args.task not in {"all", task}:
            continue
        if task == "clustering":
            run_clustering(ROOT)
        else:
            run_supervised(ROOT, task)


if __name__ == "__main__":
    main()
