"""Rebuild in an isolated copy and compare metrics, splits and predictions."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version

import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]


def main():
    work = ROOT / ".work"
    work.mkdir(exist_ok=True)
    started = time.perf_counter()
    checked = []
    with tempfile.TemporaryDirectory(prefix="clean-reproduction-", dir=work) as temporary:
        clean = Path(temporary).resolve()
        assert clean.is_relative_to(work.resolve())
        for folder in ["src", "scripts", "data"]:
            shutil.copytree(ROOT / folder, clean / folder, ignore=shutil.ignore_patterns("__pycache__"))
        env = os.environ.copy()
        env["MPLCONFIGDIR"], env["LOKY_MAX_CPU_COUNT"] = str(clean / ".work/matplotlib"), "1"
        result = subprocess.run([sys.executable, "scripts/reproduce.py"], cwd=clean, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        (work / "clean-reproduction.log").write_text(result.stdout, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Clean rebuild failed; see .work/clean-reproduction.log\n{result.stdout}")
        for task in ["regression", "classification", "clustering"]:
            names = ["comparison", "cv_comparison", "cv_fold_metrics", "splits", "test_predictions"] if task != "clustering" else ["candidates", "profiles", "assignments", "stability", "formula_audit"]
            if task == "regression":
                names += ["largest_errors", "error_segments"]
            for name in names:
                path = Path("results") / task / f"{name}.csv"
                old, new = pd.read_csv(ROOT / path), pd.read_csv(clean / path)
                volatile = [c for c in old if c.endswith("seconds")]
                assert_frame_equal(old.drop(columns=volatile), new.drop(columns=volatile),
                                   check_dtype=False, atol=1e-10, rtol=1e-10)
                checked.append(path.as_posix())
            if task != "clustering":
                for name in ["folds.json", "selection.json"]:
                    path = Path("results") / task / name
                    assert json.loads((ROOT / path).read_text(encoding="utf-8")) == json.loads((clean / path).read_text(encoding="utf-8"))
                    checked.append(path.as_posix())
    code = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "src").glob("*.py"))}
    report = {"status": "passed", "method": "fresh temporary project copy; no preexisting results; subprocess CLI recomputation",
              "same_environment": True, "different_platform_tested": False,
              "compared_artifacts": checked, "ignored_fields": ["wall-clock durations"],
              "numeric_tolerance": {"atol": 1e-10, "rtol": 1e-10}, "seconds": time.perf_counter() - started,
              "source_sha256": code}
    (ROOT / "results/reproduction_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "catboost", "optuna", "nbformat", "nbclient", "nbconvert", "ipykernel"]
    environment = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
                   "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "training_threads": 1,
                   "packages": {name: version(name) for name in packages}}
    (ROOT / "results/environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    print(f"Clean-copy reproduction passed: {len(checked)} artifacts compared in {report['seconds']:.1f}s")


if __name__ == "__main__":
    main()
