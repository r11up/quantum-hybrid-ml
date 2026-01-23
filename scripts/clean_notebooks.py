"""Clear outputs and execution counts from notebooks.

Usage:
    python scripts/clean_notebooks.py notebooks/*.ipynb
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def clean_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text())
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python scripts/clean_notebooks.py notebooks/*.ipynb")
        return 2

    for name in argv:
        path = Path(name)
        clean_notebook(path)
        print(f"Cleaned {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
