#!/usr/bin/env python3
"""The cell grid the Julia einsum runner executes, as a function of the corpus and a declaration.

`scripts/julia/einsum_runner.jl` walks `--instances DIR` and executes one cell per instance that
(a) is named in `--family` when that flag is given, (b) declares a `paths.<strategy>` entry,
(c) has `format_string` and `shapes`, and (d) is `dtype == "float64"`. A suite declaration must
therefore be exactly the product of its families, its strategy and its dtypes over the pinned
corpus, or a declared cell would be measured by nobody while the suite still claims it: the
runner used to `continue` on (b) and (d) silently, so a declaration could name an instance the arm
cannot execute and no check would notice.

This module is the Python side of that rule (the runner is the other side, and the campaign
contract tests compare the two). `select_cells` returns both halves - what the runner will execute
and what it will refuse to execute, with the reason - and `require_all` turns any dropped requested
family into a failure, because a request the arm cannot honour must not become a smaller grid.
"""
from __future__ import annotations

import json
import pathlib


def _reason(instance: dict, strategy: str) -> str | None:
    """Why the runner cannot execute this instance under `strategy`, or None if it can."""
    if "format_string" not in instance or "shapes" not in instance:
        return "no format_string/shapes"
    paths = instance.get("paths") or {}
    if strategy not in paths or not (paths[strategy] or {}).get("path"):
        declared = ", ".join(sorted(paths)) or "none"
        return f"the corpus declares no paths.{strategy} (declared: {declared})"
    dtype = instance.get("dtype")
    if dtype != "float64":
        return f"dtype {dtype!r} is not float64"
    return None


def load_instances(instances_dir: pathlib.Path) -> dict[str, dict]:
    """Every corpus instance by name, from `--instances DIR` (the runner's own readdir order)."""
    out: dict[str, dict] = {}
    for path in sorted(pathlib.Path(instances_dir).glob("*.json")):
        data = json.loads(path.read_text())
        name = str(data.get("name", ""))
        if name:
            out[name] = data
    return out


def select_cells(instances_dir: pathlib.Path, strategy: str, families):
    """`(cells, dropped)` where cells is `{family: instance}` the runner executes at `strategy`.

    `families` is the declaration's family list, or None to request every instance in the corpus;
    in both cases `require_all` (and `einsum_runner.jl` itself) errors if any requested instance
    lands in `dropped` rather than silently shrinking the grid.
    """
    corpus = load_instances(instances_dir)
    wanted = set(corpus) if families is None else set(families)
    cells: dict[str, dict] = {}
    dropped: dict[str, str] = {}
    for name in sorted(wanted):
        instance = corpus.get(name)
        if instance is None:
            dropped[name] = "the corpus has no such instance"
            continue
        reason = _reason(instance, strategy)
        if reason is not None:
            dropped[name] = reason
            continue
        cells[name] = instance
    return cells, dropped


def require_all(cells: dict[str, dict], dropped: dict[str, str], strategy: str) -> None:
    """Raise ValueError when a requested family would be silently missing from the grid."""
    if not dropped:
        return
    detail = "; ".join(f"{name}: {reason}" for name, reason in sorted(dropped.items()))
    raise ValueError(
        f"{len(dropped)} requested family/families cannot be executed at paths.{strategy} by the "
        f"Julia arm ({detail}). A declaration must be the grid the arm enumerates; refusing to "
        f"run a smaller one"
    )
