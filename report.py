"""Merge one or more results/run-*.json files into a combined summary.

Usage:
    uv run report.py results/run-*.json            # writes results/combined.md
    uv run report.py results/run-*.json -o out.md

If the same (model, condition, task) appears in several files, the most
recent file wins — so you can rerun a single model and merge over an old run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from harness import RunResult, print_summary, summarize


def load(paths: list[Path]) -> list[RunResult]:
    merged: dict[tuple[str, str, str], RunResult] = {}
    for path in sorted(paths):  # timestamped names sort chronologically
        for row in json.loads(path.read_text()):
            r = RunResult(**row)
            merged[(r.model, r.condition, r.task_id)] = r
    return list(merged.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path,
                        default=Path(__file__).parent / "results" / "combined.md")
    args = parser.parse_args()

    results = load(args.runs)
    args.output.write_text(summarize(results))
    console = Console()
    print_summary(results, console)
    console.print(f"\nCombined summary: {args.output}")


if __name__ == "__main__":
    main()
