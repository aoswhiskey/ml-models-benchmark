"""Import the exact user-provided snapshots, validating hashes before copying."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="Root of original ITMO materials")
    for name in ["cars", "pima", "food"]:
        parser.add_argument(f"--{name}", type=Path, help=f"Exact {name} CSV snapshot")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    sources = []
    for name, entry in manifest.items():
        source = getattr(args, name)
        if source is None and args.source_root:
            source = args.source_root / entry["original_path"]
        if source is None:
            parser.error(f"Supply --{name} or --source-root; see data/README.md")
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Wrong snapshot: {source}. Not copying any inputs.")
        sources.append((source, ROOT / entry["path"]))
    for source, target in sources:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        print(f"Verified {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
