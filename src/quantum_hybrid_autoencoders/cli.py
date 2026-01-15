"""Command line helpers for the repository."""

from __future__ import annotations

import argparse
from pathlib import Path

from quantum_hybrid_autoencoders.config import ExperimentPaths
from quantum_hybrid_autoencoders.quantum import check_quantum_dependencies


def _check_deps() -> int:
    status = check_quantum_dependencies()
    print("Quantum dependency status:")
    for name, installed in status.__dict__.items():
        marker = "yes" if installed else "no"
        print(f"  {name}: {marker}")
    return 0


def _init_folders(root: str) -> int:
    paths = ExperimentPaths(root=Path(root))
    paths.create()
    print(f"Created project folders under {Path(root).resolve()}")
    return 0


def _list_experiments() -> int:
    print("Available experiments:")
    print("  experiments/bot_iot_qae_improvements.py")
    print("  experiments/abide_hybrid_quantum_gnn.py")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quantum hybrid autoencoder project utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check-deps", help="Show optional quantum dependency status")
    init_parser = subparsers.add_parser("init-folders", help="Create data/results/model folders")
    init_parser.add_argument("--root", default=".", help="Repository root")
    subparsers.add_parser("list-experiments", help="List exported experiment scripts")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-deps":
        return _check_deps()
    if args.command == "init-folders":
        return _init_folders(args.root)
    if args.command == "list-experiments":
        return _list_experiments()

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
