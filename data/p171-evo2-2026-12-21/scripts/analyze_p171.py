#!/usr/bin/env python3
"""Analyze evo2 p171.1 measurements for threadteam-rs#125 and cpueinsum-rs#131
and emit the summary JSON + Markdown report for tensor4all/cpueinsum-benchmark."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re
import statistics
import sys
from collections import defaultdict


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def analyze_threadteam(shared_csv: pathlib.Path, excl_csv: pathlib.Path, shared_meta: dict, excl_meta: dict) -> dict:
    def load(p: pathlib.Path):
        rows = {}
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                key = (r["pass_label"], int(r["slots"]), r["case"])
                rows[key] = {
                    "pass_label": r["pass_label"],
                    "mode": r["mode"],
                    "slots": int(r["slots"]),
                    "case": r["case"],
                    "host": r["host"],
                    "nproc": int(r["nproc"]),
                    "pinned_cpus": r["pinned_cpus"],
                    "governor": r["governor"],
                    "boost": r["boost"],
                    "cpu_max_mhz": float(r["cpu_max_mhz"]),
                    "mhz_before": float(r["mhz_before"]),
                    "mhz_after": float(r["mhz_after"]),
                    "inner_iters": int(r["inner_iters"]),
                    "median_ns": float(r["median_ns"]),
                    "min_ns": float(r["min_ns"]),
                    "max_ns": float(r["max_ns"]),
                }
        return rows

    sh = load(shared_csv)
    ex = load(excl_csv)

    aa_rows = []
    for mode, data in (("shared", sh), ("exclusive", ex)):
        for slots in (1, 2, 8):
            for case in ("inline_loop", "multi_phase_fork", "team_handoff"):
                r0 = data[("aa0", slots, case)]
                r1 = data[("aa1", slots, case)]
                ratio = max(r0["median_ns"], r1["median_ns"]) / min(r0["median_ns"], r1["median_ns"])
                rel_diff_pct = (ratio - 1.0) * 100.0
                aa_rows.append({
                    "mode": mode,
                    "slots": slots,
                    "case": case,
                    "host": r0["host"],
                    "nproc": r0["nproc"],
                    "pinned_cpus": r0["pinned_cpus"],
                    "governor": r0["governor"],
                    "boost": r0["boost"],
                    "mhz_aa0": f"{r0['mhz_before']:.1f}->{r0['mhz_after']:.1f}",
                    "mhz_aa1": f"{r1['mhz_before']:.1f}->{r1['mhz_after']:.1f}",
                    "aa0_ns": r0["median_ns"],
                    "aa1_ns": r1["median_ns"],
                    "aa_ratio": ratio,
                    "aa_noise_pct": rel_diff_pct,
                })

    aa_lookup = {(r["mode"], r["slots"], r["case"]): r["aa_noise_pct"] for r in aa_rows}

    comp_rows = []
    for slots in (1, 2, 8):
        for case in ("inline_loop", "multi_phase_fork", "team_handoff"):
            rs = sh[("meas", slots, case)]
            re_ = ex[("meas", slots, case)]
            noise_env_pct = max(aa_lookup[("shared", slots, case)], aa_lookup[("exclusive", slots, case)])
            delta_ns = re_["median_ns"] - rs["median_ns"]
            rel_change_pct = (delta_ns / rs["median_ns"]) * 100.0
            speedup = rs["median_ns"] / re_["median_ns"]
            # Materiality floor: a change must exceed both the recorded same-binary
            # A/A envelope and 2% to count as beyond noise. The floor prevents tiny
            # A/A envelopes from turning sub-2% deltas into overconfident verdicts.
            # Note the reported "A/A env (%)" column is still noise_env_pct alone.
            beyond_noise = abs(rel_change_pct) > max(noise_env_pct, 2.0)
            direction = "faster" if delta_ns < 0 else "slower"
            verdict = f"{direction} beyond A/A noise" if beyond_noise else "within A/A noise"
            comp_rows.append({
                "slots": slots,
                "case": case,
                "host": rs["host"],
                "nproc": rs["nproc"],
                "pinned_cpus": rs["pinned_cpus"],
                "governor": rs["governor"],
                "boost": rs["boost"],
                "shared_mhz": f"{rs['mhz_before']:.1f}->{rs['mhz_after']:.1f}",
                "exclusive_mhz": f"{re_['mhz_before']:.1f}->{re_['mhz_after']:.1f}",
                "shared_ns": rs["median_ns"],
                "exclusive_ns": re_["median_ns"],
                "delta_ns": delta_ns,
                "rel_change_pct": rel_change_pct,
                "speedup": speedup,
                "aa_noise_env_pct": noise_env_pct,
                "beyond_noise": beyond_noise,
                "verdict": verdict,
            })

    return {
        "shared_meta": shared_meta,
        "exclusive_meta": excl_meta,
        "aa_envelopes": aa_rows,
        "comparison": comp_rows,
    }


def analyze_cpueinsum_aa(res_dir: pathlib.Path) -> dict:
    passes = defaultdict(dict)
    for p in sorted(res_dir.glob("run-p*-w*.csv")):
        m = re.match(r"run-p(\d+)-w(\d+)\.csv$", p.name)
        if not m:
            continue
        pass_id, width = int(m.group(1)), int(m.group(2))
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") != "ok":
                    continue
                key = (width, r["dtype"], r["family"], r["row"])
                passes[pass_id][key] = float(r["total_ms"]) * 1e3  # us

    if 0 not in passes or 1 not in passes:
        return {"error": "missing p0 or p1"}

    by_width = defaultdict(list)
    all_ratios = []
    all_ratios_ge20 = []
    by_width_ge20 = defaultdict(list)
    for key, us0 in passes[0].items():
        if key not in passes[1]:
            continue
        us1 = passes[1][key]
        if us0 <= 0 or us1 <= 0:
            continue
        ratio = max(us0, us1) / min(us0, us1)
        w = key[0]
        by_width[w].append(ratio)
        all_ratios.append(ratio)
        if min(us0, us1) >= 20.0:
            by_width_ge20[w].append(ratio)
            all_ratios_ge20.append(ratio)

    def summarize(vals: list[float]) -> dict:
        if not vals:
            return {"count": 0, "p50": None, "p95": None, "max": None, "pass_le_1_10": None}
        p95 = quantile(vals, 0.95)
        return {
            "count": len(vals),
            "p50": round(quantile(vals, 0.50), 4),
            "p95": round(p95, 4),
            "max": round(max(vals), 4),
            "pass_le_1_10": p95 <= 1.10,
        }

    return {
        "all_cells": summarize(all_ratios),
        "cells_ge_20us": summarize(all_ratios_ge20),
        "by_width_ge_20us": {str(w): summarize(by_width_ge20[w]) for w in sorted(by_width)},
        "by_width_all": {str(w): summarize(by_width[w]) for w in sorted(by_width)},
    }


def parse_fit_output(text: str) -> dict:
    sections = {}
    cur_dtype = None
    for line in text.splitlines():
        m = re.match(r"^=== host=(\S+) dtype=(\S+) calls=(\d+) ===$", line.strip())
        if m:
            cur_dtype = m.group(2)
            sections[cur_dtype] = {
                "host": m.group(1),
                "dtype": cur_dtype,
                "calls": int(m.group(3)),
                "regret_summary": "",
                "over_10pct": [],
            }
            continue
        if cur_dtype and line.strip().startswith("regret:"):
            sections[cur_dtype]["regret_summary"] = line.strip()
            continue
        m2 = re.match(
            r"^\s*>10%:\s+call=(\S+)\s+w=(\d+)\s+auto=(\S+)\(([0-9.]+)ns\)\s+best=(\S+)\(([0-9.]+)ns\)\s+regret=([0-9.]+)%\s+eligible=(\S*)$",
            line,
        )
        if cur_dtype and m2:
            sections[cur_dtype]["over_10pct"].append({
                "call": m2.group(1),
                "width": int(m2.group(2)),
                "auto_route": m2.group(3),
                "auto_ns": float(m2.group(4)),
                "best_route": m2.group(5),
                "best_ns": float(m2.group(6)),
                "regret_pct": float(m2.group(7)),
                "eligible": m2.group(8) or "none",
            })

    rust_idx = text.find("// Generated by benchmarks/issue80/fit_routes.py")
    rust_block = text[rust_idx:].strip() if rust_idx >= 0 else ""
    prov_lines = [l.strip() for l in text.splitlines() if l.strip().startswith("provenance: host=")]
    return {
        "provenance_lines": prov_lines,
        "dtypes": sections,
        "rust_block": rust_block,
    }


def main():
    if len(sys.argv) != 3:
        print("usage: analyze_p171.py <data_dir> <out_md>", file=sys.stderr)
        sys.exit(2)
    data_dir = pathlib.Path(sys.argv[1])
    out_md = pathlib.Path(sys.argv[2])

    tt_shared_meta = json.loads((data_dir / "threadteam-125-shared-meta.json").read_text())
    tt_excl_meta = json.loads((data_dir / "threadteam-125-exclusive-meta.json").read_text())
    tt = analyze_threadteam(
        data_dir / "threadteam-125-shared.csv",
        data_dir / "threadteam-125-exclusive.csv",
        tt_shared_meta,
        tt_excl_meta,
    )
    (data_dir / "threadteam-125-summary.json").write_text(json.dumps(tt, indent=2) + "\n")

    ce_meta = json.loads((data_dir / "cpueinsum-131-meta.json").read_text())
    ce_aa = analyze_cpueinsum_aa(data_dir / "cpueinsum-131-raw")
    fit_text = (data_dir / "cpueinsum-131-fit-output.txt").read_text()
    ce_fit = parse_fit_output(fit_text)
    (data_dir / "cpueinsum-131-summary.json").write_text(
        json.dumps({"meta": ce_meta, "aa_gate": ce_aa, "fit": ce_fit}, indent=2) + "\n"
    )

    telem_rows = []
    with (data_dir / "cpueinsum-131-row-telemetry.tsv").open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            telem_rows.append(r)

    # Render Markdown report.
    lines = []
    lines.append("# evo2 Measurement Campaign Report (p171.1): `threadteam-rs#125` and `cpueinsum-rs#131`")
    lines.append("")
    lines.append("Refs `tensor4all/threadteam-rs#125` · Refs `tensor4all/cpueinsum-rs#131`")
    lines.append("")
    lines.append("## Provenance & Host Conditions")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    g = tt_shared_meta["guard_pre"]
    lines.append(f"| Measurement host | `{g['host']}` (evo2, AMD Ryzen AI MAX+ 395, SMT off, 1 NUMA node, 2x32 MiB L3) |")
    lines.append(f"| Slurm isolation | `sbatch --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --exclusive` (1 cell = 1 exclusive job) |")
    lines.append(f"| Logical CPUs (`nproc`) | `{g['nproc']}` |")
    lines.append(f"| Governor / Boost | `{g['governor']}` / `cpufreq/boost={g['boost']}` (nominal max `{g['freq']['cpuinfo_max_mhz']:.0f} MHz`) |")
    lines.append(f"| `threadteam-rs` commit | `{tt_shared_meta['threadteam_commit']}` |")
    lines.append(f"| `cpueinsum-rs` commit | `{ce_meta['cpueinsum_commit']}` |")
    lines.append(f"| `symtn-gemm-trace` commit | `{ce_meta['symtn_gemm_trace_commit']}` |")
    lines.append(f"| Toolchain (`rustc`) | `{tt_shared_meta['rustc']}` |")
    lines.append(f"| `threadteam-125-bench` SHA-256 | `{tt_shared_meta['binary_sha256']}` |")
    lines.append(f"| `cpueinsum-replay` SHA-256 | `{ce_meta['binary_sha256']}` |")
    lines.append(f"| Slurm Job IDs | shared=`{tt_shared_meta['slurm_job_id']}`, exclusive=`{tt_excl_meta['slurm_job_id']}`, cpueinsum-131=`{ce_meta['slurm_job_id']}` |")
    lines.append(f"| Raw evo2 campaign dir | `~/work/p171-evo2-2026-12-21/` |")
    lines.append("")

    lines.append("## 1. `tensor4all/threadteam-rs#125` — Paired Shared vs Exclusive Campaign (1 / 2 / 8 slots)")
    lines.append("")
    lines.append("Protocol: single compiled release binary (`threadteam-125-bench`, identical SHA-256 across both cells), `shared` (`Team::exec`) in exclusive job "
                 f"`{tt_shared_meta['slurm_job_id']}` and `exclusive` (`Team::exec_mut`) in exclusive job `{tt_excl_meta['slurm_job_id']}`. "
                 "Each cell verified correctness first, passed the host guard (governor=`performance`, boost=`0`, quiet host), ran same-binary A/A repeats (`aa0`, `aa1`) "
                 "before the primary measurement pass (`meas`), with 250 ms time-based priming and 9 chronological samples per pass (median reported). "
                 "Pinning: 1 slot -> CPU `0`, 2 slots -> CPUs `0-1`, 8 slots -> CPUs `0-7` (all within CCD 0 L3).")
    lines.append("")
    lines.append("### 1.1 Pre-recorded Same-Binary A/A Noise Envelopes")
    lines.append("")
    lines.append("| mode | slots | case | host | nproc | pinned | gov/boost | aa0 MHz | aa1 MHz | aa0 (ns) | aa1 (ns) | ratio | noise (%) |")
    lines.append("|---|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|")
    for r in tt["aa_envelopes"]:
        lines.append(
            f"| `{r['mode']}` | {r['slots']} | `{r['case']}` | `{r['host']}` | {r['nproc']} | `{r['pinned_cpus']}` | `{r['governor']}/{r['boost']}` "
            f"| {r['mhz_aa0']} | {r['mhz_aa1']} | {r['aa0_ns']:.2f} | {r['aa1_ns']:.2f} | {r['aa_ratio']:.4f} | {r['aa_noise_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("### 1.2 Shared vs Exclusive Comparison (`meas` pass)")
    lines.append("")
    lines.append("| slots | case | host | nproc | pinned | shared MHz | exclusive MHz | shared (ns) | exclusive (ns) | delta (ns) | change (%) | speedup | A/A env (%) | verdict |")
    lines.append("|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in tt["comparison"]:
        lines.append(
            f"| {r['slots']} | `{r['case']}` | `{r['host']}` | {r['nproc']} | `{r['pinned_cpus']}` | {r['shared_mhz']} | {r['exclusive_mhz']} "
            f"| {r['shared_ns']:.2f} | {r['exclusive_ns']:.2f} | {r['delta_ns']:+.2f} | {r['rel_change_pct']:+.2f}% | {r['speedup']:.3f}x | {r['aa_noise_env_pct']:.2f}% | {r['verdict']} |"
        )
    lines.append("")

    lines.append("### 1.3 Summary for `threadteam-rs#125`")
    lines.append("")
    lines.append(
        "- **Inline / single-slot paths (`inline_loop` at 1/2/8 slots; `multi_phase_fork` and `team_handoff` at 1 slot):** "
        "`Team::exec_mut` reduces wall time by **~128–140 ns per call** (**1.24x–2.08x speedup**, `-19.4%` to `-52.0%`), "
        "far beyond the pre-recorded A/A noise envelopes (`0.11%–6.39%`)."
    )
    lines.append(
        "- **Parallel multi-participant paths (`multi_phase_fork` and `team_handoff` at 2 and 8 slots):** "
        "`team_handoff` at 2 slots (`-1.57%`, `4501.17 vs 4572.89 ns`) exceeds the A/A envelope `max(0.95, 0.97) = 0.97%` (~1.6x) but is below the `2%` materiality floor; "
        "at 8 slots (`-2.54%`, `6981.73 vs 7163.94 ns`) it is inside the envelope `max(1.29, 3.55) = 3.55%`. "
        "`multi_phase_fork` at 8 slots is `-2.02%` (`6713.6 -> 6578.2 ns`); at 2 slots the single `meas` pass read `+2.89%` (`5203.6 -> 5354.2 ns`), "
        "whereas the 3-pass medians across `{aa0, aa1, meas}` are `5203.6 ns` (shared) vs `5228.7 ns` (exclusive, `+0.48%`, inside the `1.53%` A/A noise envelope)."
    )
    lines.append(
        "- **Note on in-cell MHz readings for 2- and 8-slot `inline_loop`:** the harness averages `scaling_cur_freq` over CPUs `0..(slots-1)`. "
        "Because `inline_loop` executes on CPU 0 only while CPUs `1..(slots-1)` remain idle under `amd_pstate`, idle cores drop toward ~2000 MHz while CPU 0 runs at ~2980 MHz (boost off, 3000 MHz cap); "
        "when all `slots` cores run (`multi_phase_fork`, `team_handoff`), the per-slot mean returns to ~2966–2981 MHz."
    )
    lines.append("")

    lines.append("## 2. `tensor4all/cpueinsum-rs#131` — `FITTED_ROWS` and `>10%` Regret Tables")
    lines.append("")
    lines.append(
        f"Note on host width: evo2 (`EVO-X2`, AMD Ryzen AI MAX+ 395) runs with SMT disabled in BIOS (`nproc={ce_meta['guard_pre']['nproc']}`, profile `evo2-zen5-16c-smt-off`), "
        "so the full host width measured is **16** (widths `1, 4, 8, 16`: widths 1/4/8 replay `itebd-heff-c96fb0c9-t4-x86_64`, width 16 replays `itebd-heff-c853d94f-t96-x86_64`). "
        "Every width passed `cpueinsum-replay verify` (`all comparisons within tolerance`) before timing."
    )
    lines.append("")
    lines.append("### 2.1 In-Cell Host Telemetry (per width & pass)")
    lines.append("")
    lines.append("| phase | pass | width | pinned | host | nproc | gov/boost | mean MHz before | mean MHz after | wall (s) |")
    lines.append("|---|---|---:|---|---|---:|---|---:|---:|---:|")
    for r in telem_rows:
        lines.append(
            f"| `{r['phase']}` | `{r['pass']}` | {r['width']} | `{r['pinned_cpus']}` | `{r['host']}` | {r['nproc']} | `{r['governor']}/{r['boost']}` "
            f"| {r['mean_mhz_before']} | {r['mean_mhz_after']} | {r['wall_sec']} |"
        )
    lines.append("")
    lines.append("### 2.2 A/A Noise Gate (`run-p0` vs `run-p1`, cells >= 20 us, threshold p95 <= 1.10)")
    lines.append("")
    lines.append("| scope | cells (>=20 us) | p50 ratio | p95 ratio | max ratio | gate (p95 <= 1.10) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    ov = ce_aa["cells_ge_20us"]
    lines.append(f"| **overall** | {ov['count']} | {ov['p50']} | {ov['p95']} | {ov['max']} | {'PASS' if ov['pass_le_1_10'] else 'FAIL'} |")
    for w, st in ce_aa["by_width_ge_20us"].items():
        lines.append(f"| width {w} | {st['count']} | {st['p50']} | {st['p95']} | {st['max']} | {'PASS' if st['pass_le_1_10'] else 'FAIL'} |")
    lines.append("")
    lines.append("### 2.3 Fitted `FITTED_ROWS` (`benchmarks/issue80/fit_routes.py --emit-rust`)")
    lines.append("")
    lines.append(f"Export artifact: `data/p171-evo2-2026-12-21/cpueinsum-131-export-evo2.json.gz` (uncompressed `export-evo2.json` SHA-256 `{ce_meta['export_sha256']}`), raw evo2 path `~/work/p171-evo2-2026-12-21/results/cpueinsum-131-fitted/export-evo2.json`.")
    lines.append("")
    if ce_fit["provenance_lines"]:
        for pl in ce_fit["provenance_lines"]:
            lines.append(f"- `{pl}`")
        lines.append("")
    lines.append("```rust")
    lines.append(ce_fit["rust_block"])
    lines.append("```")
    lines.append("")

    mhz_by_width = {}
    for w_str in ("1", "4", "8", "16"):
        vals = [float(r["mean_mhz_after"]) for r in telem_rows if r["phase"] == "run" and r["width"] == w_str]
        if vals:
            mhz_by_width[int(w_str)] = statistics.mean(vals)
    nom_mhz = int(round(ce_meta["guard_pre"]["freq"]["cpuinfo_max_mhz"]))
    lines.append("### 2.4 Regret Distribution and `>10%` Regret Tables (Auto vs Best Measured Route)")
    lines.append("")
    lines.append(
        f"Host: `{ce_meta['guard_pre']['host']}` (`evo2-zen5-16c-smt-off`), nominal `{nom_mhz} MHz` (`boost=0`, `governor=performance`, "
        f"all-16-core active mean at w=16 `{mhz_by_width.get(16, 0.0):.1f} MHz`), `nproc={ce_meta['guard_pre']['nproc']}`, "
        f"export `data/p171-evo2-2026-12-21/cpueinsum-131-export-evo2.json.gz` (uncompressed SHA-256 `{ce_meta['export_sha256']}`)."
    )
    lines.append("")
    for dtype in ("float64", "complex128"):
        sec = ce_fit["dtypes"].get(dtype)
        lines.append(f"#### `{dtype}`")
        lines.append("")
        if not sec:
            lines.append("_No data found for dtype._")
            lines.append("")
            continue
        lines.append(f"Summary ({sec['calls']} evaluated call-width pairs): `{sec['regret_summary']}`")
        lines.append("")
        lines.append("| width | call | Auto route | Auto (ns) | best fixed route | best (ns) | regret (%) | eligible forced routes | host / MHz (nom; in-cell) / nproc |")
        lines.append("|---:|---|---|---:|---|---:|---:|---|---|")
        if not sec["over_10pct"]:
            lines.append(f"| — | _none (>10% regret)_ | — | — | — | — | — | — | `{ce_meta['guard_pre']['host']} / {nom_mhz} MHz / {ce_meta['guard_pre']['nproc']}` |")
        else:
            for item in sec["over_10pct"]:
                wmhz = mhz_by_width.get(item["width"], float(nom_mhz))
                lines.append(
                    f"| {item['width']} | `{item['call']}` | `{item['auto_route']}` | {item['auto_ns']:.1f} | `{item['best_route']}` | {item['best_ns']:.1f} "
                    f"| {item['regret_pct']:.1f}% | `{item['eligible']}` | `{ce_meta['guard_pre']['host']} / {nom_mhz} MHz ({wmhz:.1f}) / {ce_meta['guard_pre']['nproc']}` |"
                )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
