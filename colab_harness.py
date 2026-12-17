"""
colab_harness.py – Execute a Colab/Jupyter notebook locally, cell by cell.

Mocks only Colab-only bits (``!shell`` lines, ``%magic`` lines, google.colab).
Everything else runs for real, so a notebook that passes here is safe to upload.

Usage
-----
    from colab_harness import run_notebook
    run_notebook("notebook.ipynb", workdir=".tmp_run", replace=[("epochs=200", "epochs=2")])
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback
import types
from pathlib import Path


def _install_colab_mocks() -> None:
    """Provide a no-op google.colab.files so `files.download()` works locally."""
    files = types.ModuleType("google.colab.files")
    files.download = lambda *a, **k: None          # noqa: ARG005
    files.upload = lambda *a, **k: {}             # noqa: ARG005
    colab = types.ModuleType("google.colab")
    colab.files = files
    try:
        import google  # real namespace package (protobuf, gRPC, ...)
    except ImportError:
        google = types.ModuleType("google")
        google.__path__ = []
        sys.modules["google"] = google
    google.colab = colab
    sys.modules["google.colab"] = colab
    sys.modules["google.colab.files"] = files


def _clean_source(src: str) -> str:
    """Drop shell (!) and magic (%) lines that are not valid Python."""
    keep = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            continue
        keep.append(line)
    return "\n".join(keep)


def _apply_replacements(src: str, replace) -> str:
    for old, new in (replace or []):
        src = src.replace(old, new)
    return src


def run_notebook(nb_path: str | Path, workdir: str | Path = ".colab_local_run",
                 replace=None, verbose: bool = True):
    """
    Execute every code cell in *nb_path* inside *workdir*.

    Raises the first cell exception (with traceback) unless it is a no-op cell.
    Returns the final namespace dict.
    """
    nb_path = Path(nb_path).resolve()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    _install_colab_mocks()
    os.environ.setdefault("MPLBACKEND", "Agg")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__", "__file__": str(nb_path)}

    prev_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = _apply_replacements(_clean_source("".join(cell["source"])), replace)
            if not src.strip():
                continue
            if verbose:
                first = src.strip().splitlines()[0][:90]
                print(f"[harness] cell {idx:>2}: {first}")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"{nb_path.name}:cell{idx}", "exec"), ns)
            except Exception:
                sys.stderr.write(buf.getvalue())
                sys.stderr.write(f"\n[harness] FAILED in cell {idx}\n")
                traceback.print_exc()
                raise
            if verbose and buf.getvalue().strip():
                tail = buf.getvalue().strip().splitlines()
                for line in tail[-8:]:
                    print(f"           {line}")
    finally:
        os.chdir(prev_cwd)

    return ns


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run a notebook locally with Colab mocks.")
    ap.add_argument("notebook")
    ap.add_argument("--workdir", default=".colab_local_run")
    ap.add_argument("--epochs", type=str, default=None,
                    help="override 'epochs=200' with this value (smoke tests)")
    args = ap.parse_args()

    repl = [("epochs=200", f"epochs={args.epochs}")] if args.epochs else None
    run_notebook(args.notebook, workdir=args.workdir, replace=repl)
    print("[harness] notebook ran end-to-end OK")
