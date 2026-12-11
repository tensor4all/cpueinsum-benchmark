#!/usr/bin/env python3
"""Grouped-GEMM job-trace corpus parser, per-call summariser, verify hook and fit exporter (#18).

Reads `symtn-gemm-trace/1` `.jsonl.gz` captures (pinned in `pins/symtn-gemm-trace.rev`,
materialised under `extern/symtn-gemm-trace/gemm-trace-corpus/` by `scripts/setup_extern_deps.sh`):

* `summarize`   — compute per-call summary metrics (job count, distinct geometries,
                  `m*k*n` min/median/max/work-weighted median, largest-job share,
                  maximal strided-run partition `strided_batch_runs`) and write CSV/Markdown.
* `verify`      — **a manual tool, not the campaign's verify.** It replays each captured call's
                  reference in Python (matching `cpueinsum-replay`'s `EXACTNESS` fill) and writes
                  real-campaign `verify-*.csv` columns (`sum`, `sum_sq`, `max_abs`, `weighted`,
                  `status`, `tensor_file`, `output_elements`) with row-major `.f64` dumps only
                  below `full_tensor_below`. Nothing invokes it: the recorder runs the harness's
                  own `verify` (which performs the exact comparison the note in each grouped
                  descriptor describes), and no `grouped-*` suite declares `verify.arms` or
                  `verify.full_tensor_below`, because a declared threshold would have to be
                  backed by dumps the recorder's run actually wrote.
* `export-fit`  — fold `cpueinsum-replay` timed CSVs with per-call corpus summaries into a
                  JSON payload consumable by the cpueinsum route-selection fit.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pathlib
import statistics
import sys
from typing import Any, Mapping, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_columns  # noqa: E402

EXPECTED_JOB_FIELDS = [
    "a_offset",
    "b_offset",
    "c_offset",
    "m",
    "n",
    "k",
    "lda",
    "ldb",
    "ldc",
]

DTYPE_LABEL = {"F64": "float64", "C64": "complex128"}


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_capture(path: str | pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and validate one `symtn-gemm-trace/1` `.jsonl.gz` (or plain `.jsonl`) capture."""
    p = pathlib.Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"{p}: capture is empty")
    prov = records[0]
    if prov.get("kind") != "provenance" or prov.get("format") != "symtn-gemm-trace/1":
        raise ValueError(f"{p}: unexpected header record {prov!r}")
    if prov.get("job_fields") != EXPECTED_JOB_FIELDS:
        raise ValueError(
            f"{p}: expected job_fields {EXPECTED_JOB_FIELDS}, got {prov.get('job_fields')}"
        )
    calls = records[1:]
    for idx, call in enumerate(calls):
        if call.get("kind") != "call":
            raise ValueError(f"{p}: record {idx} has kind {call.get('kind')!r}, expected 'call'")
        if call.get("dtype") not in DTYPE_LABEL:
            raise ValueError(f"{p}: record {idx} has unknown dtype {call.get('dtype')!r}")
        for job in call.get("jobs") or []:
            if len(job) != 9:
                raise ValueError(f"{p}: record {idx} has malformed job descriptor {job!r}")
    return prov, calls


def strided_batch_runs(jobs: Sequence[Sequence[int]]) -> list[int]:
    """Maximal consecutive runs of same-shape, constant-stride jobs (symtn `strided_batch_runs`)."""
    n = len(jobs)
    if n == 0:
        return []
    runs: list[int] = []
    i = 0
    while i < n:
        if i + 1 == n:
            runs.append(1)
            break
        shape = tuple(jobs[i][3:9])
        if tuple(jobs[i + 1][3:9]) != shape:
            runs.append(1)
            i += 1
            continue
        stride = (
            jobs[i + 1][0] - jobs[i][0],
            jobs[i + 1][1] - jobs[i][1],
            jobs[i + 1][2] - jobs[i][2],
        )
        run_len = 2
        j = i + 2
        while j < n:
            if tuple(jobs[j][3:9]) != shape:
                break
            cur_stride = (
                jobs[j][0] - jobs[j - 1][0],
                jobs[j][1] - jobs[j - 1][1],
                jobs[j][2] - jobs[j - 1][2],
            )
            if cur_stride != stride:
                break
            run_len += 1
            j += 1
        runs.append(run_len)
        i = j
    return runs


def work_weighted_median(works: Sequence[int]) -> float:
    """Work-weighted median of per-job `m*k*n` values."""
    if not works:
        return 0.0
    ordered = sorted(int(w) for w in works)
    total = sum(ordered)
    if total == 0:
        return 0.0
    half = total / 2.0
    acc = 0
    for w in ordered:
        acc += w
        if acc >= half:
            return float(w)
    return float(ordered[-1])


def work_bin(total_mkn: int) -> str:
    if total_mkn < 10_000:
        return "<1e4"
    if total_mkn < 1_000_000:
        return "1e4..1e6"
    if total_mkn < 100_000_000:
        return "1e6..1e8"
    return ">=1e8"


def required_lengths(jobs: Sequence[Sequence[int]], ops: Sequence[str]) -> tuple[int, int, int]:
    """Required `(lhs_len, rhs_len, out_len)` buffer lengths in elements."""
    op_a, op_b = (ops[0], ops[1]) if len(ops) >= 2 else ("N", "N")
    lhs_len = rhs_len = out_len = 0
    for a_off, b_off, c_off, m, n, k, lda, ldb, ldc in jobs:
        a_cols = k if op_a == "N" else m
        a_rows = m if op_a == "N" else k
        b_cols = n if op_b == "N" else k
        b_rows = k if op_b == "N" else n
        if a_rows > 0 and a_cols > 0:
            lhs_len = max(lhs_len, a_off + (a_cols - 1) * lda + a_rows)
        if b_rows > 0 and b_cols > 0:
            rhs_len = max(rhs_len, b_off + (b_cols - 1) * ldb + b_rows)
        if m > 0 and n > 0:
            out_len = max(out_len, c_off + (n - 1) * ldc + m)
    return lhs_len, rhs_len, out_len


def summarize_call(stem: str, index: int, call: Mapping[str, Any]) -> dict[str, Any]:
    """Per-call summary metrics requested by cpueinsum-benchmark#18."""
    jobs = call["jobs"]
    works = [int(j[3]) * int(j[4]) * int(j[5]) for j in jobs]
    total_mkn = sum(works)
    geoms = {tuple(j[3:9]) for j in jobs}
    runs = strided_batch_runs(jobs)
    _, _, out_len = required_lengths(jobs, call.get("ops") or ["N", "N"])
    dtype_label = DTYPE_LABEL[call["dtype"]]
    return {
        "capture": stem,
        "family": f"{stem}:r{index:03d}",
        "model": call.get("model", ""),
        "chi_states": int(call.get("chi_states", 0)),
        "chi_multiplets": int(call.get("chi_multiplets", 0)),
        "dtype": dtype_label,
        "step": call.get("step", ""),
        "multiplicity": int(call.get("multiplicity", 1)),
        "ops": ",".join(call.get("ops") or ["N", "N"]),
        "jobs": len(jobs),
        "distinct_geometries": len(geoms),
        "total_mkn": total_mkn,
        "mkn_min": min(works) if works else 0,
        "mkn_median": float(statistics.median(works)) if works else 0.0,
        "mkn_max": max(works) if works else 0,
        "mkn_weighted_median": work_weighted_median(works),
        "largest_job_share": (max(works) / total_mkn) if total_mkn > 0 else 0.0,
        "strided_runs": runs,
        "strided_run_count": len(runs),
        "recorded_runs": list(call.get("runs") or []),
        "output_elements": out_len * (2 if dtype_label == "complex128" else 1),
        "work_bin": work_bin(total_mkn),
    }


def _re_lhs(i: int) -> float:
    return float((i % 7) - 3)


def _re_rhs(i: int) -> float:
    return float((i % 5) - 2)


def _im_lhs(i: int) -> float:
    return float((i % 3) - 1)


def _im_rhs(i: int) -> float:
    return float(((i + 1) % 3) - 1)


def replay_call_reference(call: Mapping[str, Any]) -> list[float]:
    """Deterministic small-integer reference replay matching `cpueinsum-replay::EXACTNESS`.

    Returns the flat real sequence of output elements (`f64` values for `F64`, interleaved
    `[re, im, ...]` pairs for `C64`) so `campaign_toolkit.diagnostics` can compute exact
    scalars and full-tensor `.f64` dumps.
    """
    jobs = call["jobs"]
    ops = call.get("ops") or ["N", "N"]
    op_a, op_b = ops[0], ops[1]
    is_complex = call["dtype"] == "C64"
    lhs_len, rhs_len, out_len = required_lengths(jobs, ops)

    if not is_complex:
        a = [_re_lhs(i) for i in range(lhs_len)]
        b = [_re_rhs(i) for i in range(rhs_len)]
        c = [0.0] * out_len
        for a_off, b_off, c_off, m, n, k, lda, ldb, ldc in jobs:
            for col in range(n):
                c_base = c_off + col * ldc
                for row in range(m):
                    acc = 0.0
                    for p in range(k):
                        ai = a_off + (p * lda + row if op_a == "N" else row * lda + p)
                        bi = b_off + (col * ldb + p if op_b == "N" else p * ldb + col)
                        acc += a[ai] * b[bi]
                    c[c_base + row] = acc
        return c

    a_c = [complex(_re_lhs(i), _im_lhs(i)) for i in range(lhs_len)]
    b_c = [complex(_re_rhs(i), _im_rhs(i)) for i in range(rhs_len)]
    c_c = [0j] * out_len
    for a_off, b_off, c_off, m, n, k, lda, ldb, ldc in jobs:
        for col in range(n):
            c_base = c_off + col * ldc
            for row in range(m):
                acc = 0j
                for p in range(k):
                    ai = a_off + (p * lda + row if op_a == "N" else row * lda + p)
                    bi = b_off + (col * ldb + p if op_b == "N" else p * ldb + col)
                    va = a_c[ai].conjugate() if op_a == "C" else a_c[ai]
                    vb = b_c[bi].conjugate() if op_b == "C" else b_c[bi]
                    acc += va * vb
                c_c[c_base + row] = acc
    flat: list[float] = []
    for z in c_c:
        flat.append(z.real)
        flat.append(z.imag)
    return flat


def verify_capture_to_csv(
    capture_path: str | pathlib.Path,
    out_csv: str | pathlib.Path,
    *,
    regime: str = "grouped",
    row_name: str = "sequential",
    threads: int = 1,
    families: set[str] | None = None,
    full_tensor_below: int = verify_columns.DEFAULT_FULL_TENSOR_BELOW,
    max_mkn: int | None = None,
) -> pathlib.Path:
    """Replay selected calls from a capture and emit a real-campaign `verify-*.csv`."""
    p = pathlib.Path(capture_path)
    stem = p.name.removesuffix(".jsonl.gz").removesuffix(".jsonl")
    _, calls = load_capture(p)
    rows: list[dict[str, object]] = []
    for idx, call in enumerate(calls):
        fam = f"{stem}:r{idx:03d}"
        if families is not None and fam not in families:
            continue
        summary = summarize_call(stem, idx, call)
        base: dict[str, object] = {
            "regime": regime,
            "family": fam,
            "dtype": summary["dtype"],
            "order": "",
            "m": "1",
            "n": "1",
            "k": "",
            "batch": "1",
            "row": row_name,
            "threads": str(threads),
            "output_elements": str(summary["output_elements"]),
        }
        if max_mkn is not None and summary["total_mkn"] > max_mkn:
            base["status"] = "skipped"
            base["note"] = f"total_mkn {summary['total_mkn']} exceeds --max-mkn {max_mkn}"
        else:
            base["status"] = "ok"
            base["note"] = ""
            base["_values"] = replay_call_reference(call)
        rows.append(base)
    return verify_columns.write_verify_csv(out_csv, rows, full_tensor_below=full_tensor_below)


def render_summary_markdown(corpus_dir: pathlib.Path, summaries: Sequence[dict[str, Any]]) -> str:
    """Render a compact, reproducible Markdown summary of all captures in `corpus_dir`."""
    by_capture: dict[str, list[dict[str, Any]]] = {}
    for s in summaries:
        by_capture.setdefault(s["capture"], []).append(s)

    lines = [
        "# Grouped-GEMM job-trace corpus summary (#18)",
        "",
        "Generated by `scripts/grouped_corpus.py summarize` from the pinned captures in",
        "`extern/symtn-gemm-trace/gemm-trace-corpus/` (`pins/symtn-gemm-trace.rev`).",
        "The raw `.jsonl.gz` captures stay external (materialised and SHA-256 verified by",
        "`scripts/setup_extern_deps.sh`); this file records the per-capture and per-bin summary.",
        "",
        "## Captures",
        "",
        "Equal calls of a capture are one *distinct* call record with a multiplicity, so every",
        "column below except `distinct calls` counts *occurrences* (`x multi.`): `calls` is the call",
        "count, `jobs` the GEMM-job count, and the last three restrict those calls by kind.",
        "",
        "| capture | sha256 (prefix) | distinct calls | calls (x multi.) | f64 calls (x multi.) | c64 calls (x multi.) | jobs (x multi.) | single-job calls (x multi.) | calls with strided runs (x multi.) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stem in sorted(by_capture):
        rows = by_capture[stem]
        gz = corpus_dir / f"{stem}.jsonl.gz"
        digest = sha256_file(gz)[:12] if gz.is_file() else "-"
        total_calls = sum(r["multiplicity"] for r in rows)
        n_f64 = sum(r["multiplicity"] for r in rows if r["dtype"] == "float64")
        n_c64 = sum(r["multiplicity"] for r in rows if r["dtype"] == "complex128")
        n_jobs = sum(r["multiplicity"] * r["jobs"] for r in rows)
        single = sum(r["multiplicity"] for r in rows if r["jobs"] == 1)
        strided = sum(r["multiplicity"] for r in rows if any(rl > 1 for rl in r["strided_runs"]))
        lines.append(
            f"| `{stem}` | `{digest}` | {len(rows)} | {total_calls} | {n_f64} | {n_c64} | "
            f"{n_jobs} | {single} | {strided} |"
        )

    lines += [
        "",
        "## Work-bin distribution (`total m*k*n` per distinct call record)",
        "",
        "| capture | `<1e4` | `1e4..1e6` | `1e6..1e8` | `>=1e8` | median largest-job share | median distinct geometries |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stem in sorted(by_capture):
        rows = by_capture[stem]
        counts = {b: sum(1 for r in rows if r["work_bin"] == b) for b in ("<1e4", "1e4..1e6", "1e6..1e8", ">=1e8")}
        med_share = statistics.median(r["largest_job_share"] for r in rows)
        med_geom = statistics.median(r["distinct_geometries"] for r in rows)
        lines.append(
            f"| `{stem}` | {counts['<1e4']} | {counts['1e4..1e6']} | {counts['1e6..1e8']} | "
            f"{counts['>=1e8']} | {med_share:.2f} | {med_geom:.1f} |"
        )

    lines += [
        "",
        "## Regenerate",
        "",
        "```sh",
        "./scripts/setup_extern_deps.sh",
        "python3 scripts/grouped_corpus.py summarize \\",
        "    --corpus-dir extern/symtn-gemm-trace/gemm-trace-corpus \\",
        "    --summary-md docs/grouped-gemm-corpus.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def export_fit_dataset(
    timed_csvs: Sequence[pathlib.Path],
    corpus_dir: pathlib.Path,
) -> dict[str, Any]:
    """Join `cpueinsum-replay` timed CSV rows with per-call corpus summaries for route fitting."""
    summary_by_family: dict[str, dict[str, Any]] = {}
    captures_meta: dict[str, str] = {}
    for gz in sorted(corpus_dir.glob("*.jsonl.gz")):
        stem = gz.name.removesuffix(".jsonl.gz")
        captures_meta[stem] = sha256_file(gz)
        _, calls = load_capture(gz)
        for idx, call in enumerate(calls):
            s = summarize_call(stem, idx, call)
            summary_by_family[s["family"]] = s

    records: list[dict[str, Any]] = []
    for path in timed_csvs:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                fam = row.get("family", "")
                meta = summary_by_family.get(fam, {})
                records.append(
                    {
                        "source_csv": path.name,
                        "family": fam,
                        "dtype": row.get("dtype", ""),
                        "row": row.get("row", ""),
                        "threads": int(row["threads"]) if row.get("threads") else 0,
                        "status": row.get("status", ""),
                        "total_ms": float(row["total_ms"]) if row.get("total_ms") else None,
                        "route_observed": row.get("route_observed", ""),
                        "jobs": meta.get("jobs"),
                        "distinct_geometries": meta.get("distinct_geometries"),
                        "total_mkn": meta.get("total_mkn"),
                        "mkn_weighted_median": meta.get("mkn_weighted_median"),
                        "largest_job_share": meta.get("largest_job_share"),
                        "strided_runs": meta.get("strided_runs"),
                        "work_bin": meta.get("work_bin"),
                    }
                )
    return {
        "schema_version": 1,
        "format": "cpueinsum-grouped-fit/1",
        "captures_sha256": captures_meta,
        "records": records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summarize", help="compute per-call summary CSV and/or Markdown")
    p_sum.add_argument("--corpus-dir", required=True, type=pathlib.Path)
    p_sum.add_argument("--summary-csv", type=pathlib.Path, default=None)
    p_sum.add_argument("--summary-md", type=pathlib.Path, default=None)

    p_ver = sub.add_parser(
        "verify",
        help="MANUAL: replay selected grouped calls into a real-campaign verify CSV "
             "(the campaign itself runs `cpueinsum-replay verify`, which compares exactly; "
             "no suite declares this hook as evidence)",
    )
    p_ver.add_argument("--capture", required=True, type=pathlib.Path)
    p_ver.add_argument("--csv", required=True, type=pathlib.Path)
    p_ver.add_argument("--regime", default="grouped")
    p_ver.add_argument("--row", default="sequential")
    p_ver.add_argument("--threads", type=int, default=1)
    p_ver.add_argument("--family", default=None)
    p_ver.add_argument("--full-tensor-below", type=int, default=verify_columns.DEFAULT_FULL_TENSOR_BELOW)
    p_ver.add_argument("--max-mkn", type=int, default=None)

    p_exp = sub.add_parser("export-fit", help="export timed CSVs joined with per-call corpus metrics")
    p_exp.add_argument("--corpus-dir", required=True, type=pathlib.Path)
    p_exp.add_argument("--csv", action="append", required=True, type=pathlib.Path)
    p_exp.add_argument("--out", required=True, type=pathlib.Path)

    args = ap.parse_args(argv)
    if args.cmd == "summarize":
        summaries: list[dict[str, Any]] = []
        for gz in sorted(args.corpus_dir.glob("*.jsonl.gz")):
            stem = gz.name.removesuffix(".jsonl.gz")
            _, calls = load_capture(gz)
            for idx, call in enumerate(calls):
                summaries.append(summarize_call(stem, idx, call))
        if not summaries:
            sys.exit(f"ERROR: no *.jsonl.gz captures found under {args.corpus_dir}")
        if args.summary_csv:
            args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
            fields = [
                "capture", "family", "model", "chi_states", "chi_multiplets", "dtype", "step",
                "multiplicity", "ops", "jobs", "distinct_geometries", "total_mkn", "mkn_min",
                "mkn_median", "mkn_max", "mkn_weighted_median", "largest_job_share",
                "strided_runs", "strided_run_count", "output_elements", "work_bin",
            ]
            with open(args.summary_csv, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for s in summaries:
                    row = {k: (json.dumps(s[k]) if isinstance(s[k], list) else s[k]) for k in fields}
                    writer.writerow(row)
        md = render_summary_markdown(args.corpus_dir, summaries)
        if args.summary_md:
            args.summary_md.parent.mkdir(parents=True, exist_ok=True)
            args.summary_md.write_text(md)
        else:
            print(md)
        return 0

    if args.cmd == "verify":
        fams = {f.strip() for f in args.family.split(",") if f.strip()} if args.family else None
        verify_capture_to_csv(
            args.capture,
            args.csv,
            regime=args.regime,
            row_name=args.row,
            threads=args.threads,
            families=fams,
            full_tensor_below=args.full_tensor_below,
            max_mkn=args.max_mkn,
        )
        return 0

    if args.cmd == "export-fit":
        payload = export_fit_dataset(args.csv, args.corpus_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
