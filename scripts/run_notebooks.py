"""Execute each notebook in a new kernel; export standalone offline HTML."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
for key, value in {"MPLCONFIGDIR": "matplotlib", "IPYTHONDIR": "ipython", "JUPYTER_RUNTIME_DIR": "jupyter-runtime"}.items():
    os.environ.setdefault(key, str(WORK / value))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", choices=["01_regression", "02_classification", "03_clustering"])
    args = parser.parse_args()
    kernel_root = WORK / "jupyter"
    kernel_dir = kernel_root / "kernels/ml-benchmark"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "ML benchmark", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = os.pathsep.join([str(kernel_root), str(Path(sys.prefix) / "share/jupyter")])
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if args.notebook:
        paths = [p for p in paths if p.stem == args.notebook]
    executed = []
    for path in paths:
        start = time.perf_counter()
        print(f"Fresh kernel: {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
        client = NotebookClient(notebook, timeout=600, startup_timeout=60, kernel_name="ml-benchmark",
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        if any(o.output_type == "error" for c in notebook.cells for o in c.get("outputs", [])):
            raise RuntimeError(f"Error output in {path.name}")
        notebook.metadata["kernelspec"] = {"display_name": "Python 3", "name": "python3", "language": "python"}
        nbformat.write(notebook, path)
        exporter = HTMLExporter(template_name="classic", exclude_input=True,
                                exclude_input_prompt=True, exclude_output_prompt=True)
        body, _ = exporter.from_notebook_node(notebook, resources={"metadata": {"name": path.stem}})
        body = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", body, flags=re.IGNORECASE)
        body = re.sub(r'<link\b[^>]*href=[\"\']https?://[^>]*>', "", body, flags=re.IGNORECASE)
        style = """<style>body{background:#f4f6f8;color:#243746;font-family:Arial,sans-serif;line-height:1.55}
        #notebook-container{max-width:1220px;margin:24px auto;padding:32px;background:#fff;box-shadow:none}
        h1{font-size:29px!important;line-height:1.3!important}h2{color:#245b78;margin-top:28px!important}
        .text_cell_render{font-size:15px}table{font-size:11px!important}img{max-width:100%;height:auto}
        @media print{body{background:white}#notebook-container{margin:0;padding:0}}</style>"""
        body = body.replace("</head>", style + "</head>")
        target = ROOT / "reports" / f"{path.stem}.html"
        target.parent.mkdir(exist_ok=True)
        target.write_text(body, encoding="utf-8")
        seconds = time.perf_counter() - start
        count = sum(c.cell_type == "code" for c in notebook.cells)
        executed.append({"notebook": path.name, "code_cells": count, "seconds": seconds, "errors": 0, "fresh_kernel": True})
        print(f"Executed {count} cells in {seconds:.1f}s; exported {target.name}", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/notebook_execution.json").write_text(json.dumps(executed, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
