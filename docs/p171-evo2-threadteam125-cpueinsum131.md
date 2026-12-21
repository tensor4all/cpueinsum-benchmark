# evo2 Measurement Campaign Report (p171.1): `threadteam-rs#125` and `cpueinsum-rs#131`

Refs `tensor4all/threadteam-rs#125` · Refs `tensor4all/cpueinsum-rs#131`

## Provenance & Host Conditions

| Item | Value |
|---|---|
| Measurement host | `EVO-X2` (evo2, AMD Ryzen AI MAX+ 395, SMT off, 1 NUMA node, 2x32 MiB L3) |
| Slurm isolation | `sbatch --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --exclusive` (1 cell = 1 exclusive job) |
| Logical CPUs (`nproc`) | `16` |
| Governor / Boost | `performance` / `cpufreq/boost=0` (nominal max `3000 MHz`) |
| `threadteam-rs` commit | `daacabc56660a464811ff0c502286b122ddc46e6` |
| `cpueinsum-rs` commit | `903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60` |
| `symtn-gemm-trace` commit | `f8206b55018b74c9aaf52d7aa6cbec46db65920c` |
| Toolchain (`rustc`) | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| `threadteam-125-bench` SHA-256 | `f0e31e4e40f9ee45939258b363e4c21d52c8aa662a9096a596dca211bba6408a` |
| `cpueinsum-replay` SHA-256 | `ff4f78046b4687847375c53774e8b37153a535464762b57b3bcb07937ad60c2d` |
| Slurm Job IDs | shared=`858`, exclusive=`859`, cpueinsum-131=`860` |
| Raw evo2 campaign dir | `~/work/p171-evo2-2026-12-21/` |

## 1. `tensor4all/threadteam-rs#125` — Paired Shared vs Exclusive Campaign (1 / 2 / 8 slots)

Protocol: single compiled release binary (`threadteam-125-bench`, identical SHA-256 across both cells), `shared` (`Team::exec`) in exclusive job `858` and `exclusive` (`Team::exec_mut`) in exclusive job `859`. Each cell verified correctness first, passed the host guard (governor=`performance`, boost=`0`, quiet host), ran same-binary A/A repeats (`aa0`, `aa1`) before the primary measurement pass (`meas`), with 250 ms time-based priming and 9 chronological samples per pass (median reported). Pinning: 1 slot -> CPU `0`, 2 slots -> CPUs `0-1`, 8 slots -> CPUs `0-7` (all within CCD 0 L3).

### 1.1 Pre-recorded Same-Binary A/A Noise Envelopes

| mode | slots | case | host | nproc | pinned | gov/boost | aa0 MHz | aa1 MHz | aa0 (ns) | aa1 (ns) | ratio | noise (%) |
|---|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `shared` | 1 | `inline_loop` | `EVO-X2` | 16 | `0` | `performance/0` | 2988.8->2984.4 | 2986.5->2978.6 | 269.59 | 269.19 | 1.0015 | 0.15% |
| `shared` | 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | `performance/0` | 2984.4->2985.9 | 2978.6->2984.5 | 661.35 | 661.41 | 1.0001 | 0.01% |
| `shared` | 1 | `team_handoff` | `EVO-X2` | 16 | `0` | `performance/0` | 2985.9->2979.8 | 2984.5->2985.6 | 298.08 | 298.26 | 1.0006 | 0.06% |
| `shared` | 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2985.4->2489.7 | 2985.6->2493.2 | 267.63 | 267.81 | 1.0007 | 0.07% |
| `shared` | 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2489.7->2974.4 | 2493.2->2980.7 | 5177.34 | 5249.75 | 1.0140 | 1.40% |
| `shared` | 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2974.4->2981.4 | 2980.7->2979.4 | 4689.40 | 4645.29 | 1.0095 | 0.95% |
| `shared` | 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2484.3->2123.3 | 2952.4->2123.4 | 275.06 | 267.03 | 1.0301 | 3.01% |
| `shared` | 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2123.3->2967.5 | 2123.4->2965.9 | 6776.59 | 6783.52 | 1.0010 | 0.10% |
| `shared` | 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2967.5->2971.7 | 2965.9->2965.8 | 7256.62 | 7164.28 | 1.0129 | 1.29% |
| `exclusive` | 1 | `inline_loop` | `EVO-X2` | 16 | `0` | `performance/0` | 2987.1->2984.9 | 2985.8->2984.7 | 139.36 | 140.43 | 1.0077 | 0.77% |
| `exclusive` | 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | `performance/0` | 2984.9->2985.3 | 2984.7->2985.1 | 532.81 | 537.88 | 1.0095 | 0.95% |
| `exclusive` | 1 | `team_handoff` | `EVO-X2` | 16 | `0` | `performance/0` | 2985.3->2985.0 | 2985.1->2985.3 | 169.28 | 169.47 | 1.0011 | 0.11% |
| `exclusive` | 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2984.8->2490.2 | 2980.1->2490.8 | 129.91 | 129.03 | 1.0068 | 0.68% |
| `exclusive` | 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2490.2->2980.2 | 2490.9->2982.1 | 5228.68 | 5149.65 | 1.0153 | 1.53% |
| `exclusive` | 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | `performance/0` | 2980.2->2977.0 | 2982.1->2981.4 | 4511.03 | 4467.69 | 1.0097 | 0.97% |
| `exclusive` | 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2972.7->2123.5 | 2940.9->2123.3 | 137.04 | 128.81 | 1.0639 | 6.39% |
| `exclusive` | 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2123.5->2967.2 | 2123.3->2964.8 | 6646.26 | 6746.07 | 1.0150 | 1.50% |
| `exclusive` | 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | `performance/0` | 2967.2->2971.2 | 2964.8->2967.6 | 7111.66 | 7364.13 | 1.0355 | 3.55% |

### 1.2 Shared vs Exclusive Comparison (`meas` pass)

| slots | case | host | nproc | pinned | shared MHz | exclusive MHz | shared (ns) | exclusive (ns) | delta (ns) | change (%) | speedup | A/A env (%) | verdict |
|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `inline_loop` | `EVO-X2` | 16 | `0` | 2987.8->2984.2 | 2988.4->2982.7 | 268.99 | 139.47 | -129.51 | -48.15% | 1.929x | 0.77% | faster beyond A/A noise |
| 1 | `multi_phase_fork` | `EVO-X2` | 16 | `0` | 2984.2->2984.6 | 2982.7->2981.0 | 661.29 | 532.72 | -128.57 | -19.44% | 1.241x | 0.95% | faster beyond A/A noise |
| 1 | `team_handoff` | `EVO-X2` | 16 | `0` | 2984.6->2983.1 | 2981.0->2982.6 | 298.00 | 169.65 | -128.35 | -43.07% | 1.757x | 0.11% | faster beyond A/A noise |
| 2 | `inline_loop` | `EVO-X2` | 16 | `0-1` | 2982.9->2490.1 | 2983.7->2491.9 | 268.18 | 129.66 | -138.52 | -51.65% | 2.068x | 0.68% | faster beyond A/A noise |
| 2 | `multi_phase_fork` | `EVO-X2` | 16 | `0-1` | 2490.1->2979.4 | 2491.9->2980.4 | 5203.60 | 5354.22 | +150.62 | +2.89% | 0.972x | 1.53% | slower beyond A/A noise |
| 2 | `team_handoff` | `EVO-X2` | 16 | `0-1` | 2979.4->2979.7 | 2980.4->2981.0 | 4572.89 | 4501.17 | -71.71 | -1.57% | 1.016x | 0.97% | exceeds A/A env (1.6x), below 2% materiality floor |
| 8 | `inline_loop` | `EVO-X2` | 16 | `0-7` | 2968.0->2123.4 | 2946.5->2123.2 | 268.75 | 129.01 | -139.73 | -52.00% | 2.083x | 6.39% | faster beyond A/A noise |
| 8 | `multi_phase_fork` | `EVO-X2` | 16 | `0-7` | 2123.4->2967.5 | 2123.2->2967.9 | 6713.64 | 6578.24 | -135.40 | -2.02% | 1.021x | 1.50% | faster beyond A/A noise |
| 8 | `team_handoff` | `EVO-X2` | 16 | `0-7` | 2967.5->2968.4 | 2967.9->2969.5 | 7163.94 | 6981.73 | -182.20 | -2.54% | 1.026x | 3.55% | within A/A noise |

### 1.3 Summary for `threadteam-rs#125`

- **Inline / single-slot paths (`inline_loop` at 1/2/8 slots; `multi_phase_fork` and `team_handoff` at 1 slot):** `Team::exec_mut` reduces wall time by **~128–140 ns per call** (**1.24x–2.08x speedup**, `-19.4%` to `-52.0%`), far beyond the pre-recorded A/A noise envelopes (`0.11%–6.39%`).
- **Parallel multi-participant paths (`multi_phase_fork` and `team_handoff` at 2 and 8 slots):** `team_handoff` at 8 slots (`-2.54%`) is within its `3.55%` A/A noise envelope. At 2 slots (`-1.57%`) the change exceeds the recorded `0.97%` A/A envelope by ~1.6x but is below the `2%` materiality floor applied on top of the envelope in `scripts/analyze_p171.py`, so it is classified as within noise rather than slower beyond A/A noise. `multi_phase_fork` at 8 slots is `-2.02%` (`6713.6 -> 6578.2 ns`); at 2 slots the single `meas` pass read `+2.89%` (`5203.6 -> 5354.2 ns`), whereas the 3-pass medians across `{aa0, aa1, meas}` are `5203.6 ns` (shared) vs `5228.7 ns` (exclusive, `+0.48%`, inside the `1.53%` A/A noise envelope).
- **Note on in-cell MHz readings for 2- and 8-slot `inline_loop`:** the harness averages `scaling_cur_freq` over CPUs `0..(slots-1)`. Because `inline_loop` executes on CPU 0 only while CPUs `1..(slots-1)` remain idle under `amd_pstate`, idle cores drop toward ~2000 MHz while CPU 0 runs at ~2980 MHz (boost off, 3000 MHz cap); when all `slots` cores run (`multi_phase_fork`, `team_handoff`), the per-slot mean returns to ~2966–2981 MHz.

## 2. `tensor4all/cpueinsum-rs#131` — `FITTED_ROWS` and `>10%` Regret Tables

Note on host width: evo2 (`EVO-X2`, AMD Ryzen AI MAX+ 395) runs with SMT disabled in BIOS (`nproc=16`, profile `evo2-zen5-16c-smt-off`), so the full host width measured is **16** (widths `1, 4, 8, 16`: widths 1/4/8 replay `itebd-heff-c96fb0c9-t4-x86_64`, width 16 replays `itebd-heff-c853d94f-t96-x86_64`). Every width passed `cpueinsum-replay verify` (`all comparisons within tolerance`) before timing.

### 2.1 In-Cell Host Telemetry (per width & pass)

| phase | pass | width | pinned | host | nproc | gov/boost | mean MHz before | mean MHz after | wall (s) |
|---|---|---:|---|---|---:|---|---:|---:|---:|
| `verify` | `verify` | 1 | `0` | `EVO-X2` | 16 | `performance/0` | 2788.59 | 2370.02 | 5 |
| `verify` | `verify` | 4 | `0-3` | `EVO-X2` | 16 | `performance/0` | 2430.35 | 2551.58 | 4 |
| `verify` | `verify` | 8 | `0-7` | `EVO-X2` | 16 | `performance/0` | 2369.22 | 2614.03 | 4 |
| `verify` | `verify` | 16 | `0-15` | `EVO-X2` | 16 | `performance/0` | 2429.97 | 2970.37 | 3 |
| `run` | `p0` | 1 | `0` | `EVO-X2` | 16 | `performance/0` | 2431.33 | 2308.56 | 160 |
| `run` | `p0` | 4 | `0-3` | `EVO-X2` | 16 | `performance/0` | 2487.16 | 2308.29 | 154 |
| `run` | `p0` | 8 | `0-7` | `EVO-X2` | 16 | `performance/0` | 2491.46 | 2495.70 | 153 |
| `run` | `p0` | 16 | `0-15` | `EVO-X2` | 16 | `performance/0` | 2432.22 | 2968.40 | 184 |
| `run` | `p1` | 1 | `0` | `EVO-X2` | 16 | `performance/0` | 2486.53 | 2368.63 | 159 |
| `run` | `p1` | 4 | `0-3` | `EVO-X2` | 16 | `performance/0` | 2548.89 | 2367.83 | 154 |
| `run` | `p1` | 8 | `0-7` | `EVO-X2` | 16 | `performance/0` | 2368.51 | 2616.72 | 153 |
| `run` | `p1` | 16 | `0-15` | `EVO-X2` | 16 | `performance/0` | 2370.99 | 2961.04 | 184 |

### 2.2 A/A Noise Gate (`run-p0` vs `run-p1`, cells >= 20 us, threshold p95 <= 1.10)

| scope | cells (>=20 us) | p50 ratio | p95 ratio | max ratio | gate (p95 <= 1.10) |
|---|---:|---:|---:|---:|---|
| **overall** | 664 | 1.0071 | 1.0834 | 1.1872 | PASS |
| width 1 | 203 | 1.0068 | 1.0525 | 1.1872 | PASS |
| width 4 | 156 | 1.0045 | 1.067 | 1.1406 | PASS |
| width 8 | 146 | 1.0075 | 1.0564 | 1.0978 | PASS |
| width 16 | 159 | 1.0134 | 1.0942 | 1.1859 | PASS |

### 2.3 Fitted `FITTED_ROWS` (`benchmarks/issue80/fit_routes.py --emit-rust`)

Export artifact: `data/p171-evo2-2026-12-21/cpueinsum-131-export-evo2.json.gz` (uncompressed `export-evo2.json` SHA-256 `c3932f3baac131f1f8693a86b3f10f622d32db494bd9be4570b45195663cee6c`), raw evo2 path `~/work/p171-evo2-2026-12-21/results/cpueinsum-131-fitted/export-evo2.json`.

- `provenance: host=evo2-zen5-16c-smt-off cpu_mhz=3000 nproc=16 corpus_digest=7a791baf44a119d2 campaign_commit=903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60`

```rust
// Generated by benchmarks/issue80/fit_routes.py
pub(crate) const FITTED_ROWS: &[RouteTableRow] = &[
    RouteTableRow {
        class: HostClassKey {
            vendor: "AuthenticAMD",
            family: 26,
            model: 112,
            cpus: 16,
        },
        dtype: DType::C64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60",
            host: "evo2-zen5-16c-smt-off",
            cpu_mhz: 3000,
            nproc: 16,
        },
        default_width: 16,
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 153.015,
                muladds_per_ns: 18.022658,
                parallel_ns: 0.000,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2786,
            },
            task_ns: 1.741,
            per_geometry_ns: 200.000,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 93.459,
                muladds_per_ns: 5.082843,
                parallel_ns: 640.608,
                per_width_ns: 59.772,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.4791,
            },
            task_ns: 82.612,
            per_geometry_ns: 309.551,
            tile_muladds: 1034.2,
        },
        strided_runs: Some(
            RouteFit {
                fit: ItemFit {
                    fixed_ns: 420.000,
                    muladds_per_ns: 17.085478,
                    parallel_ns: 350.000,
                    per_width_ns: 0.979,
                    slow: 0.0,
                    slow_per_width_ns: 0.0,
                    gain_margin: 0.3705,
                },
                task_ns: 294.000,
                per_geometry_ns: 71.429,
                tile_muladds: 0.0,
            }
        ),
    },
    RouteTableRow {
        class: HostClassKey {
            vendor: "AuthenticAMD",
            family: 26,
            model: 112,
            cpus: 16,
        },
        dtype: DType::F64,
        provenance: FitProvenance {
            corpus_digest: "7a791baf44a119d2",
            campaign_commit: "903eb400a1d8d9cbc34d7aaca6c2a6807d0efb60",
            host: "evo2-zen5-16c-smt-off",
            cpu_mhz: 3000,
            nproc: 16,
        },
        default_width: 16,
        per_job: RouteFit {
            fit: ItemFit {
                fixed_ns: 67.480,
                muladds_per_ns: 11.480754,
                parallel_ns: 0.000,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.1557,
            },
            task_ns: 0.000,
            per_geometry_ns: 175.665,
            tile_muladds: 0.0,
        },
        fused: RouteFit {
            fit: ItemFit {
                fixed_ns: 103.415,
                muladds_per_ns: 2.356275,
                parallel_ns: 11.704,
                per_width_ns: 0.000,
                slow: 0.0,
                slow_per_width_ns: 0.0,
                gain_margin: 0.2186,
            },
            task_ns: 0.000,
            per_geometry_ns: 279.439,
            tile_muladds: 14864.1,
        },
        strided_runs: Some(
            RouteFit {
                fit: ItemFit {
                    fixed_ns: 400.000,
                    muladds_per_ns: 41.233106,
                    parallel_ns: 1010.000,
                    per_width_ns: 82.964,
                    slow: 0.0,
                    slow_per_width_ns: 0.0,
                    gain_margin: 0.5054,
                },
                task_ns: 377.181,
                per_geometry_ns: 80.500,
                tile_muladds: 0.0,
            }
        ),
    },
];
```

### 2.4 Regret Distribution and `>10%` Regret Tables (Auto vs Best Measured Route)

Host: `EVO-X2` (`evo2-zen5-16c-smt-off`), nominal `3000 MHz` (`boost=0`, `governor=performance`, all-16-core active mean at w=16 `2964.7 MHz`), `nproc=16`, export `data/p171-evo2-2026-12-21/cpueinsum-131-export-evo2.json.gz` (uncompressed SHA-256 `c3932f3baac131f1f8693a86b3f10f622d32db494bd9be4570b45195663cee6c`).

#### `float64`

Summary (442 evaluated call-width pairs): `regret: p50=0.0000 p90=0.6600 p95=2.2067 max=5.1507 over_10pct=81`

| width | call | Auto route | Auto (ns) | best fixed route | best (ns) | regret (%) | eligible forced routes | host / MHz (nom; in-cell) / nproc |
|---:|---|---|---:|---|---:|---:|---|---|
| 16 | `itebd-heff-c853d94f-t96-x86_64:r003` | `strided_runs` | 9823.1 | `per_job` | 8080.5 | 21.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r006` | `strided_runs` | 6870.0 | `per_job` | 5681.5 | 20.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r012` | `strided_runs` | 87510.2 | `per_job` | 21704.3 | 303.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r013` | `strided_runs` | 40590.7 | `per_job` | 22022.3 | 84.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r014` | `strided_runs` | 199577.4 | `per_job` | 35947.8 | 455.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r015` | `strided_runs` | 23111.7 | `per_job` | 14027.6 | 64.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r016` | `strided_runs` | 22987.8 | `per_job` | 14105.2 | 63.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r017` | `strided_runs` | 216019.2 | `per_job` | 38254.4 | 464.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r022` | `strided_runs` | 99222.8 | `per_job` | 50020.5 | 98.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r023` | `strided_runs` | 3996359.0 | `per_job` | 1033067.5 | 286.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r024` | `strided_runs` | 1852306.5 | `per_job` | 640167.5 | 189.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r025` | `strided_runs` | 9586868.0 | `per_job` | 2111853.5 | 354.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r026` | `strided_runs` | 2240734.5 | `fused` | 828423.8 | 170.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r027` | `strided_runs` | 2233089.5 | `fused` | 830231.2 | 169.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r028` | `strided_runs` | 9649446.0 | `fused` | 2847026.0 | 238.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r107` | `fused` | 10734.5 | `per_job` | 4905.0 | 118.8% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r112` | `fused` | 21114.3 | `per_job` | 7331.4 | 188.0% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r149` | `fused` | 21771.3 | `per_job` | 6120.4 | 255.7% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r199` | `fused` | 26309.3 | `per_job` | 4341.2 | 506.0% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r200` | `fused` | 26905.4 | `per_job` | 4553.8 | 490.8% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r201` | `fused` | 166013.2 | `per_job` | 28400.6 | 484.5% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r202` | `fused` | 140275.6 | `per_job` | 29612.6 | 373.7% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r207` | `fused` | 293294.2 | `per_job` | 78672.1 | 272.8% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r213` | `fused` | 408445.7 | `per_job` | 66406.4 | 515.1% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r000` | `per_job` | 958.5 | `strided_runs` | 866.3 | 10.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r000` | `per_job` | 964.0 | `strided_runs` | 872.6 | 10.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r001` | `strided_runs` | 3066.0 | `per_job` | 2614.5 | 17.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r001` | `strided_runs` | 3377.4 | `per_job` | 2819.3 | 19.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r002` | `strided_runs` | 3945.9 | `per_job` | 3215.7 | 22.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r003` | `strided_runs` | 5560.6 | `per_job` | 4275.1 | 30.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r003` | `strided_runs` | 5805.2 | `per_job` | 3896.8 | 49.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r006` | `strided_runs` | 5953.7 | `per_job` | 4111.3 | 44.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r006` | `strided_runs` | 6014.4 | `per_job` | 3687.3 | 63.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r012` | `strided_runs` | 84508.8 | `per_job` | 44893.5 | 88.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r012` | `strided_runs` | 85321.3 | `per_job` | 25026.5 | 240.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r013` | `strided_runs` | 136175.4 | `per_job` | 46497.3 | 192.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r013` | `strided_runs` | 71582.2 | `per_job` | 27198.7 | 163.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r014` | `strided_runs` | 198023.4 | `per_job` | 102015.5 | 94.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r014` | `strided_runs` | 196853.2 | `per_job` | 53954.2 | 264.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r015` | `strided_runs` | 67299.7 | `per_job` | 39241.9 | 71.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r015` | `strided_runs` | 35353.1 | `per_job` | 23007.3 | 53.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r016` | `strided_runs` | 68038.0 | `per_job` | 39256.3 | 73.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r016` | `strided_runs` | 35467.6 | `per_job` | 23112.6 | 53.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r017` | `strided_runs` | 217931.8 | `per_job` | 109390.8 | 99.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r017` | `strided_runs` | 218718.6 | `per_job` | 58290.2 | 275.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r022` | `strided_runs` | 94114.5 | `per_job` | 48380.5 | 94.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r023` | `strided_runs` | 8172488.0 | `per_job` | 2341757.0 | 249.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r023` | `strided_runs` | 4206287.0 | `per_job` | 1266976.5 | 232.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r024` | `strided_runs` | 6892225.5 | `per_job` | 2377676.0 | 189.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r024` | `strided_runs` | 3671214.5 | `per_job` | 1210619.0 | 203.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r025` | `strided_runs` | 19725602.0 | `per_job` | 5524259.5 | 257.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r025` | `strided_runs` | 10229616.5 | `per_job` | 2938685.0 | 248.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r026` | `strided_runs` | 2139308.0 | `per_job` | 1501796.5 | 42.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r027` | `strided_runs` | 2141588.0 | `per_job` | 1523235.0 | 40.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r028` | `strided_runs` | 20115301.5 | `per_job` | 5753146.5 | 249.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r028` | `strided_runs` | 10627003.0 | `per_job` | 3265499.0 | 225.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 774.1 | `strided_runs` | 687.4 | 12.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r108` | `per_job` | 772.6 | `strided_runs` | 699.1 | 10.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 771.4 | `strided_runs` | 687.0 | 12.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r111` | `per_job` | 780.0 | `strided_runs` | 695.1 | 12.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 771.2 | `strided_runs` | 686.2 | 12.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 803.1 | `strided_runs` | 692.4 | 16.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r115` | `per_job` | 765.8 | `strided_runs` | 689.7 | 11.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 616.5 | `strided_runs` | 528.9 | 16.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 610.8 | `strided_runs` | 525.4 | 16.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r144` | `per_job` | 617.2 | `strided_runs` | 531.0 | 16.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r146` | `strided_runs` | 14745.1 | `per_job` | 7868.7 | 87.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r146` | `strided_runs` | 8869.8 | `per_job` | 5310.7 | 67.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 606.7 | `strided_runs` | 529.3 | 14.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 611.0 | `strided_runs` | 529.5 | 15.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r148` | `per_job` | 608.8 | `strided_runs` | 526.5 | 15.6% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r150` | `strided_runs` | 14687.0 | `per_job` | 7988.9 | 83.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r150` | `strided_runs` | 8826.1 | `per_job` | 5317.0 | 66.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r152` | `per_job` | 248914.0 | `fused` | 182863.8 | 36.1% | `fused` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r152` | `fused` | 97185.9 | `per_job` | 30307.6 | 220.7% | `fused` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 616.2 | `strided_runs` | 533.4 | 15.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 606.8 | `strided_runs` | 526.4 | 15.3% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r153` | `per_job` | 622.1 | `strided_runs` | 536.3 | 16.0% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r155` | `strided_runs` | 7470.0 | `per_job` | 4808.0 | 55.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r157` | `per_job` | 249907.5 | `fused` | 183441.3 | 36.2% | `fused` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r157` | `fused` | 97081.8 | `per_job` | 30337.3 | 220.0% | `fused` | `EVO-X2 / 3000 MHz (2556.2) / 16` |

#### `complex128`

Summary (311 evaluated call-width pairs): `regret: p50=0.0000 p90=0.0568 p95=0.1680 max=5.0069 over_10pct=24`

| width | call | Auto route | Auto (ns) | best fixed route | best (ns) | regret (%) | eligible forced routes | host / MHz (nom; in-cell) / nproc |
|---:|---|---|---:|---|---:|---:|---|---|
| 16 | `itebd-heff-c853d94f-t96-x86_64:r007` | `fused` | 24670.4 | `per_job` | 17170.6 | 43.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r018` | `fused` | 308101.6 | `per_job` | 187741.7 | 64.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r021` | `fused` | 404745.7 | `per_job` | 189551.6 | 113.5% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r029` | `per_job` | 7870954.0 | `fused` | 6858170.0 | 14.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r030` | `fused` | 1831967.0 | `per_job` | 886169.8 | 106.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r031` | `fused` | 1833303.0 | `per_job` | 893832.2 | 105.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r032` | `per_job` | 9043102.0 | `fused` | 7390319.5 | 22.4% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r153` | `fused` | 66798.6 | `per_job` | 28519.6 | 134.2% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r176` | `fused` | 31179.0 | `per_job` | 9479.4 | 228.9% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r189` | `fused` | 31049.4 | `per_job` | 9534.4 | 225.7% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r190` | `fused` | 66041.7 | `per_job` | 40716.0 | 62.2% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r217` | `fused` | 29763.9 | `per_job` | 4955.0 | 500.7% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r218` | `fused` | 565535.0 | `per_job` | 484206.7 | 16.8% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 16 | `itebd-heff-c853d94f-t96-x86_64:r224` | `fused` | 733087.2 | `per_job` | 631180.5 | 16.1% | `fused` | `EVO-X2 / 3000 MHz (2964.7) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r019` | `per_job` | 161225.3 | `fused` | 105915.0 | 52.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r020` | `per_job` | 157956.1 | `fused` | 105836.9 | 49.2% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r161` | `per_job` | 791.3 | `strided_runs` | 714.7 | 10.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r161` | `per_job` | 788.8 | `strided_runs` | 705.4 | 11.8% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r165` | `per_job` | 790.7 | `strided_runs` | 718.1 | 10.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r165` | `per_job` | 789.0 | `strided_runs` | 706.3 | 11.7% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r169` | `per_job` | 593265.0 | `fused` | 317045.6 | 87.1% | `fused` | `EVO-X2 / 3000 MHz (2338.1) / 16` |
| 1 | `itebd-heff-c96fb0c9-t4-x86_64:r170` | `per_job` | 792.7 | `strided_runs` | 714.9 | 10.9% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2338.6) / 16` |
| 8 | `itebd-heff-c96fb0c9-t4-x86_64:r170` | `per_job` | 789.8 | `strided_runs` | 704.6 | 12.1% | `fused,strided_runs` | `EVO-X2 / 3000 MHz (2556.2) / 16` |
| 4 | `itebd-heff-c96fb0c9-t4-x86_64:r174` | `per_job` | 592060.2 | `fused` | 315345.9 | 87.7% | `fused` | `EVO-X2 / 3000 MHz (2338.1) / 16` |

