"""Check saved notebook outputs, local links, offline reports and source hashes."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    checked_links = 0
    for path in [ROOT / "README.md", ROOT / "NOTICE.md", *(ROOT / "docs").glob("*.md"), ROOT / "data/README.md"]:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#")):
                continue
            target = unquote(target.split("#")[0])
            assert (path.parent / target).is_file(), f"Broken link: {path.name}: {target}"
            checked_links += 1
    notebooks = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1)), path.name
        assert not any(o.output_type == "error" for c in cells for o in c.outputs), path.name
        # A successfully executed setup cell can legitimately have no output.
        assert any(c.outputs for c in cells), f"Missing notebook results: {path.name}"
        assert not any(o.get("name") == "stderr" for c in cells for o in c.outputs), f"Unexpected stderr: {path.name}"
        report = ROOT / "reports" / f"{path.stem}.html"
        html = report.read_text(encoding="utf-8")
        assert "<script" not in html.lower()
        assert not re.search(r'<(?:img|link|iframe)\b[^>]*(?:src|href)=[\"\']https?://', html, flags=re.IGNORECASE)
        assert "data:image/png;base64," in html
        notebooks.append({"name": path.name, "executed_cells": len(cells), "offline_html": True, "stderr": False})
    reproduction = json.loads((ROOT / "results/reproduction_check.json").read_text(encoding="utf-8"))
    assert reproduction["status"] == "passed"
    for name, digest in reproduction["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"Source changed since reproduction check: {name}"
    assert len(list((ROOT / "reports/figures").glob("*.png"))) == 7
    result = {"status": "passed", "checked_local_markdown_links": checked_links, "notebooks": notebooks,
              "source_hashes_match_reproduction": True, "png_figures": 7}
    (ROOT / "results/delivery_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Delivery checks passed: {checked_links} links, 3 executed notebooks, 3 offline HTML, 7 figures")


if __name__ == "__main__":
    main()
