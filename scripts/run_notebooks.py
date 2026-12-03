"""Notebook'ları yerinde çalıştırır (nbclient).

    python scripts/run_notebooks.py notebooks/01_eda.ipynb [...]
    python scripts/run_notebooks.py notebooks/03_final_test.ipynb --stop-before-tag part-b

--stop-before-tag: etiketli ilk hücreden önce durur (Bölüm A → kilit commit'i → Bölüm B).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run(path: Path, stop_tag: str | None, timeout: int) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            if stop_tag and stop_tag in cell.metadata.get("tags", []):
                print(f"{path.name}: '{stop_tag}' etiketinde durdu (hücre {i})")
                break
            client.execute_cell(cell, i)
    nbformat.write(nb, path)
    print("çalıştırıldı:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="+", type=Path)
    ap.add_argument("--stop-before-tag")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    for p in a.notebooks:
        run(p, a.stop_before_tag, a.timeout)


if __name__ == "__main__":
    main()
