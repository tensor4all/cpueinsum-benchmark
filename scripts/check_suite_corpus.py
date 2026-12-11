#!/usr/bin/env python3
"""Every declared suite is exactly the grid its arm can enumerate over the pinned corpus.

A suite is a promise: these families, these strategies, these dtypes and these thread budgets.
Nothing in a YAML file can make the arm measure a cell, so a declaration is only true if it
equals the grid the arm's own enumeration produces. This check compares the two for every
`suites_dir` of a campaign descriptor, and it is the reason `ci.yml` runs it once per descriptor:

* the Rust einsum suites (`benchmarks/suites`) declare the instance corpus minus the documented
  exclusions (`gen_suite_from_census.py::EXCLUDED`), at one strategy per suite, and every declared
  family must have `format_string`/`shapes`, a non-empty `paths.<strategy>.path`, and a dtype
  covered by the suite's declared `dtypes`;
* the isolated Julia arms (`benchmarks/omeinsum/suites`, `benchmarks/tensoroperations/suites`)
  declare the same corpus, and every declared family must additionally satisfy the Julia runner's
  `dtype == "float64"` rule (`scripts/julia/cells.py`, the Python side of the runner's own rule -
  a family the runner would refuse is a cell no arm measures);
* the grouped-GEMM suites (`benchmarks/grouped-m4max/suites`, `benchmarks/grouped-xeon9242/suites`)
  declare the call records of one dtype in the capture their declared widths replay, as assigned
  by the descriptor's `--width-capture`.

Usage (one descriptor at a time; `ci.yml` does this for each):
    CAMPAIGN_DESCRIPTOR=benchmarks/omeinsum/campaign.yaml python3 scripts/check_suite_corpus.py
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "julia"))

import cells as julia_cells  # noqa: E402
import gen_suite_from_census  # noqa: E402
import grouped_corpus  # noqa: E402


def declared_families(suite: dict) -> set[str]:
    return {family for group in suite["family_groups"].values() for family in group}


def harness_args(descriptor: dict) -> list[str]:
    return list((descriptor.get("measured") or {}).get("harness_args") or [])


def arg_value(args: list[str], flag: str, default: str) -> str:
    return args[args.index(flag) + 1] if flag in args else default


def width_captures(args: list[str]) -> dict[int, str]:
    """`--width-capture 1=cap-a,4=cap-a,16=cap-b` as `{width: capture stem}`."""
    raw = arg_value(args, "--width-capture", "")
    out: dict[int, str] = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        width, _, capture = pair.partition("=")
        out[int(width)] = capture
    return out


JULIA_ARMS = frozenset({"omeinsum", "tensoroperations"})


def _rust_reason(instance: dict, strategy: str, allowed_dtypes: set[str] | None) -> str | None:
    """Why the Rust harness cannot execute this instance under `strategy`, or None if it can."""
    if "format_string" not in instance or "shapes" not in instance:
        return "no format_string/shapes"
    paths = instance.get("paths") or {}
    if strategy not in paths or not (paths[strategy] or {}).get("path"):
        declared = ", ".join(sorted(paths)) or "none"
        return f"the corpus declares no paths.{strategy} (declared: {declared})"
    dtype = instance.get("dtype")
    if allowed_dtypes is not None and dtype not in allowed_dtypes:
        return f"dtype {dtype!r} is not in the suite's declared dtypes {sorted(allowed_dtypes)}"
    return None


def check_einsum_suites(
    suites,
    instances_dir: pathlib.Path,
    problems: list[str],
    *,
    arm: str | None = None,
) -> None:
    instances = julia_cells.load_instances(instances_dir)
    corpus = set(instances)
    expected = corpus - set(gen_suite_from_census.EXCLUDED)
    is_julia_arm = arm is None or arm in JULIA_ARMS
    for suite in suites:
        declared = declared_families(suite)
        if declared != expected:
            problems.append(
                f"{suite['id']}: declared but not in the pinned corpus "
                f"{sorted(declared - expected)}; in the corpus but not declared "
                f"{sorted(expected - declared)}"
            )
        run = suite["runs"][0]
        allowed_dtypes = set(run["dtypes"]) if "dtypes" in run else None
        for row in run["engines"]:
            if is_julia_arm:
                _cells, dropped = julia_cells.select_cells(instances_dir, row, declared)
            else:
                dropped = {}
                for family in sorted(declared):
                    inst = instances.get(family)
                    if inst is None:
                        dropped[family] = "the corpus has no such instance"
                        continue
                    reason = _rust_reason(inst, row, allowed_dtypes)
                    if reason is not None:
                        dropped[family] = reason
            arm_label = arm or "einsum"
            for family, reason in sorted(dropped.items()):
                problems.append(
                    f"{suite['id']}: declares {family}, which the {arm_label} arm cannot execute "
                    f"at paths.{row}: {reason}"
                )


def check_grouped_suites(suites, descriptor: dict, problems: list[str]) -> None:
    args = harness_args(descriptor)
    corpus_dir = ROOT / arg_value(args, "--corpus-dir", "extern/symtn-gemm-trace/gemm-trace-corpus")
    captures = width_captures(args)
    calls: dict[str, dict[str, list[dict]]] = {}
    for capture in sorted(set(captures.values())):
        path = corpus_dir / f"{capture}.jsonl.gz"
        if not path.exists():
            problems.append(
                f"the descriptor assigns a width to capture {capture!r}, but {path} is missing "
                f"(run scripts/setup_extern_deps.sh)"
            )
            continue
        _prov, records = grouped_corpus.load_capture(path)
        calls[capture] = {}
        for idx, record in enumerate(records):
            calls[capture].setdefault(str(record["dtype"]), []).append(
                f"{capture}:r{idx:03d}"
            )
    for suite in suites:
        widths = [int(t) for t in suite["runs"][0]["threads"]]
        dtypes = list(suite["runs"][0]["dtypes"])
        unknown = [t for t in widths if t not in captures]
        if unknown:
            problems.append(
                f"{suite['id']}: declares width(s) {unknown} that the descriptor's "
                f"--width-capture does not assign to any capture"
            )
            continue
        if len(dtypes) != 1:
            problems.append(
                f"{suite['id']}: declares {len(dtypes)} dtypes; a grouped suite is one dtype "
                f"because one capture file holds both of them"
            )
            continue
        label = {v: k for k, v in grouped_corpus.DTYPE_LABEL.items()}.get(dtypes[0])
        expected: set[str] | None = None
        for width in widths:
            capture = captures[width]
            if capture not in calls:
                continue  # already reported as a missing capture file
            if label is None:
                problems.append(f"{suite['id']}: dtype {dtypes[0]!r} is not a capture dtype")
                expected = None
                break
            here = set(calls[capture].get(label, []))
            if expected is None:
                expected = here
            elif expected != here:
                problems.append(
                    f"{suite['id']}: width {width} replays capture {capture!r}, whose "
                    f"{dtypes[0]} call records are not the ones of the suite's other widths "
                    f"({sorted(here ^ expected)}); one suite cannot span two corpora"
                )
        if expected is None:
            continue
        declared = declared_families(suite)
        if declared != expected:
            problems.append(
                f"{suite['id']}: declared but not in the pinned capture {sorted(declared - expected)}; "
                f"in the capture but not declared {sorted(expected - declared)}"
            )


def check(descriptor_path: pathlib.Path, root: pathlib.Path = ROOT) -> list[str]:
    descriptor = yaml.safe_load(descriptor_path.read_text())
    suites_dir = root / descriptor["suites_dir"]
    paths = sorted(suites_dir.glob("*.yaml"))
    if not paths:
        return [f"{suites_dir}: no suites declared"]
    suites = [yaml.safe_load(p.read_text()) for p in paths]
    problems: list[str] = []
    measured = descriptor.get("measured") or {}
    if "--width-capture" in harness_args(descriptor):
        check_grouped_suites(suites, descriptor, problems)
    else:
        instances_dir = root / arg_value(
            harness_args(descriptor), "--instances",
            "extern/tenferro-einsum-benchmark/data/instances",
        )
        if not instances_dir.is_dir():
            return [f"{instances_dir}: missing (run scripts/setup_extern_deps.sh)"]
        check_einsum_suites(suites, instances_dir, problems, arm=descriptor.get("id"))
    if not problems:
        total = sum(len(declared_families(s)) for s in suites)
        print(f"{descriptor['suites_dir']}: {len(suites)} suite(s), {total} declared family "
              f"membership(s), exactly the grid the pinned corpus enumerates ({measured.get('name')})")
    for problem in problems:
        print(f"FAIL {problem}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--descriptor", default=None,
                    help="campaign descriptor (default: $CAMPAIGN_DESCRIPTOR or benchmarks/campaign.yaml)")
    ap.add_argument("--root", default=None)
    args = ap.parse_args(argv)
    rel = args.descriptor or os.environ.get("CAMPAIGN_DESCRIPTOR") or "benchmarks/campaign.yaml"
    root = pathlib.Path(args.root) if args.root else ROOT
    return 1 if check(root / rel, root) else 0


if __name__ == "__main__":
    sys.exit(main())
