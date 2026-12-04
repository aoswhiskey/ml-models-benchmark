"""Build the GitHub bundle; omit local data, environments and scratch files."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = ["README.md", "NOTICE.md", ".gitignore", ".gitattributes", "requirements.txt", "requirements-lock.txt", "requirements-pdf.txt"]
FOLDERS = [".github", "src", "scripts", "tests", "notebooks", "docs", "data", "results", "reports"]


def included_files():
    paths = [ROOT / name for name in TOP_LEVEL]
    for folder in FOLDERS:
        for path in (ROOT / folder).rglob("*"):
            relative = path.relative_to(ROOT)
            if not path.is_file() or path.is_symlink():
                continue
            if "__pycache__" in relative.parts or ".ipynb_checkpoints" in relative.parts:
                continue
            if relative.parts[:2] == ("data", "raw"):
                continue
            if relative.as_posix() != "results/release_manifest.json":
                paths.append(path)
    return sorted(paths)


def main():
    paths = included_files()
    manifest = {"purpose": "GitHub-ready files, local raw snapshots excluded",
                "excluded": ["data/raw/*.csv", ".venv", ".work", "__pycache__", ".git"],
                "hashes_exclude": ["results/release_manifest.json", "the ZIP itself"],
                "files": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    release = ROOT / "results/release_manifest.json"
    release.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths.append(release)
    archive = ROOT.parent / "ml-models-benchmark.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for path in paths:
            bundle.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(paths)
        assert all("/data/raw/" not in name and "/.venv/" not in name and "/.work/" not in name for name in bundle.namelist())
    print(f"Created {archive.name}: {len(paths)} files, {archive.stat().st_size / 1024**2:.2f} MiB; integrity passed")


if __name__ == "__main__":
    main()
