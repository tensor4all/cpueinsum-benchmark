#!/usr/bin/env python3
"""Emit declared `skipped` rows for an isolated Julia arm when Julia or its package is missing.

Both timed CSVs (`--mode run`) and real-campaign verify CSVs (`--mode verify`) keep the
exact campaign schema so a missing Julia runtime or package is recorded as a declared
`skipped` cell with its reason in `note`, never a crash.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "julia"))
import verify_columns  # noqa: E402
import cells as julia_cells  # noqa: E402

TIMED_HEADER = [
    "regime",
    "family",
    "dtype",
    "order",
    "m",
    "n",
    "k",
    "batch",
    "row",
    "threads",
    "status",
    "note",
    "total_ms",
    "per_item_us",
    "samples_ms",
    "rayon_threads",
    "vendor_threads",
    "case_m",
    "case_n",
    "case_k",
]


def output_elements_of(instance: dict) -> int:
    lhs, _, rhs = instance["format_string"].partition("->")
    dims: dict[str, int] = {}
    for sub, shape in zip(lhs.split(","), instance["shapes"]):
        for ch, extent in zip(sub, shape):
            dims[ch] = int(extent)
    if not rhs:
        return 1
    return math.prod(dims[ch] for ch in rhs)


def load_instances(instances_dir: pathlib.Path, strategy: str, families: set[str] | None) -> list[dict]:
    selected, dropped = julia_cells.select_cells(instances_dir, strategy, families)
    # A requested family the arm cannot execute must not vanish into a shorter CSV: that is the
    # grid the declaration claims, and the skipped rows are the evidence that it ran.
    julia_cells.require_all(selected, dropped, strategy)
    return [selected[name] for name in sorted(selected)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["run", "verify"], required=True)
    ap.add_argument("--instances", required=True, type=pathlib.Path)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--regime", default=None,
                    help="the population label (default: the arm's own name)")
    ap.add_argument("--arm", default="omeinsum", help="which Julia arm (defaults the regime)")
    ap.add_argument("--family", default=None)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--csv", required=True, type=pathlib.Path)
    args = ap.parse_args(argv)

    families = (
        {f.strip() for f in args.family.split(",") if f.strip()}
        if args.family
        else None
    )
    if args.regime is None:
        args.regime = args.arm
    # A skipped row is not a measurement, so `threads`/`rayon_threads`/`vendor_threads` record the
    # budget that was *requested*: nothing ran and nothing was read back. The runner writes the
    # counts it read back on every row that did run, and refuses a clamped budget.
    try:
        instances = load_instances(args.instances, args.strategy, families)
    except ValueError as exc:
        print(f"emit_skipped: {exc}", file=sys.stderr)
        return 2

    if args.mode == "verify":
        rows = []
        for inst in instances:
            rows.append(
                {
                    "regime": args.regime,
                    "family": inst["name"],
                    "dtype": inst["dtype"],
                    "order": "",
                    "m": "1",
                    "n": "1",
                    "k": "",
                    "batch": "1",
                    "row": args.strategy,
                    "threads": str(args.threads),
                    "status": "skipped",
                    "note": args.reason,
                    "output_elements": str(output_elements_of(inst)),
                }
            )
        verify_columns.write_verify_csv(args.csv, rows, full_tensor_below=0)
        return 0

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIMED_HEADER)
        writer.writeheader()
        for inst in instances:
            shapes = inst["shapes"]
            input_len = sum(math.prod(sh) for sh in shapes)
            out_elems = output_elements_of(inst)
            writer.writerow(
                {
                    "regime": args.regime,
                    "family": inst["name"],
                    "dtype": inst["dtype"],
                    "order": "",
                    "m": "1",
                    "n": "1",
                    "k": "",
                    "batch": "1",
                    "row": args.strategy,
                    "threads": str(args.threads),
                    "status": "skipped",
                    "note": args.reason,
                    "total_ms": "",
                    "per_item_us": "",
                    "samples_ms": "",
                    "rayon_threads": str(args.threads),
                    "vendor_threads": str(args.threads),
                    "case_m": str(len(shapes)),
                    "case_n": str(input_len),
                    "case_k": str(out_elems),
                }
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
