# cpueinsum-benchmark

The benchmark campaign for [cpueinsum-rs](https://github.com/tensor4all/cpueinsum-rs):
results keyed by **library commit × hardware profile**, with the staleness of every cell
visible rather than implied.

| | |
|---|---|
| Results site | [tensor4all.org/cpueinsum-benchmark](https://tensor4all.org/cpueinsum-benchmark/) — the pages, per-instance charts, trend charts and history |
| Latest results | [`result-v2/cpueinsum/INDEX.md`](result-v2/cpueinsum/INDEX.md) — generated; older pages in [`HISTORY.md`](result-v2/cpueinsum/HISTORY.md) |
| Declarations | [`benchmarks/suites/`](benchmarks/suites/) — the frozen `einsum-opt_size` and `einsum-opt_flops` suites, generated from the pinned harness's own census |
| Reference revision | [`pins/cpueinsum-rs.rev`](pins/cpueinsum-rs.rev) — what `status` is measured against |
| Agent workflow | [`AGENTS.md`](AGENTS.md) — how a run is taken, and what must not be worked around |

## What is measured

Each contraction strategy of the [einsum instance
corpus](https://github.com/tensor4all/tenferro-einsum-benchmark) is declared as its own suite so
tables compare independent implementations rather than two schedules of one library:

| suite | contraction order |
|---|---|
| `einsum-opt_size` | the corpus's `paths.opt_size` order — minimizes the largest intermediate |
| `einsum-opt_flops` | the corpus's `paths.opt_flops` order — minimizes the operation count |

Independent implementations run as separate provider arms sharing the same CSV schema:

| descriptor | arm | entry point |
|---|---|---|
| [`benchmarks/campaign.yaml`](benchmarks/campaign.yaml) | `cpueinsum` (Rust) | `cpueinsum-bench` |
| [`benchmarks/omeinsum/campaign.yaml`](benchmarks/omeinsum/campaign.yaml) | `omeinsum` (OMEinsum.jl, path-forced) | `scripts/julia/harness-omeinsum.sh` |
| [`benchmarks/tensoroperations/campaign.yaml`](benchmarks/tensoroperations/campaign.yaml) | `tensoroperations` (TensorOperations.jl, path-forced) | `scripts/julia/harness-tensoroperations.sh` |

Each Julia arm is isolated in its own project (`scripts/julia/Project.toml` + `Manifest.toml` for
OMEinsum.jl; `scripts/julia/tensoroperations/Project.toml` for TensorOperations.jl): a missing
Julia runtime or package emits declared `skipped` rows and the harness exits non-zero, so an arm
that measured nothing is never read as a clean verify.

What each arm can prove differs, and the suites say so rather than implying more:

* `cpueinsum-bench` at the pin writes `sum`, `sum_sq`, `max_abs`, `weighted`, `status`,
  `tensor_file` and `output_elements`, but its weight is SplitMix64 on `i * golden` without the
  golden-gamma step — the toolkit's `weight(i-1)` — so its `verify --diagnostics-csv` is the
  legacy column set and it emits no tensor dump. Its cross-implementation evidence is its own
  `--reference-csv` check against `data/reference/omeinsum-<strategy>.csv`, passed through
  `verify_args`.
* the Julia arms do emit the canonical `weighted` and gated row-major `.f64` dumps, but nothing
  joins them with another arm yet.
* no suite declares `verify.arms`/`verify.full_tensor_below`: the toolkit's cross-arm join reads
  the other arm's `verify-*.csv` from `data/verify/<arm>/<suite>/` and refuses a missing or empty
  directory, and no such file is committed (the Julia arms cannot be run on every host that
  records this campaign). Declaring it is a one-file change once the CSV exists, and
  `tests/test_campaign_contracts.py` refuses a declaration whose `verify_dir` is missing, empty
  or lacks the canonical columns.

Every instance fixes its own extents, so the declared identity shape is the numeric sentinel
`n = 1` and the real operand geometry travels in `case_m`/`case_n`/`case_k` (and
`output_elements` in `verify-*.csv`).

Thirteen of the corpus's fourteen instances are declared.
`str_mps_varying_inner_product_200` is refused by the harness's own cross-row verification at
every thread budget (`MISMATCH(opt_flops) rel_err=NaN`, exit 1), so a declaration containing
it cannot be recorded; the evidence and the decision are in
[`docs/verify-refusal-str_mps-varying-inner-product-200.md`](docs/verify-refusal-str_mps-varying-inner-product-200.md),
and the omission is printed in the suite and on every page that quotes it.

The harness lives in the measured repository (`crates/cpueinsum-bench`) and is built out of
the same checkout as the library it measures, so the recorded commit describes both.

## How it works

The campaign owns its declarations, its pins and its launcher; the machinery is the shared
[`campaign-toolkit`](https://github.com/tensor4all/campaign-toolkit), pinned in
`requirements.txt`, the one toolkit pin.

```bash
./scripts/setup_extern_deps.sh      # clone cpueinsum-rs and the instance corpus, at their pins
./scripts/setup_extern_deps.sh --measured ../cpueinsum-rs --corpus ../tenferro-einsum-benchmark

# regenerate the frozen suite from the pinned harness's own census (only when the
# harness or the corpus moves; the committed file is what CI checks)
python3 scripts/gen_suite_from_census.py \
    --binary target/cpueinsum-rev/1030db32c860/bin/cpueinsum-bench \
    --instances extern/tenferro-einsum-benchmark/data/instances \
    --revision "$(git -C extern/cpueinsum-rs rev-parse HEAD)" \
    --out benchmarks/suites/<suite>.yaml

# record one cell: build, verify, measure, validate, report, publish, reindex
python3 scripts/v2/record_run.py zen5-cpu einsum-opt_size

# check that the committed index is what the generator produces
python3 scripts/v2/gen_index.py --check

# check that every suite declares exactly the grid its pinned corpus enumerates
CAMPAIGN_DESCRIPTOR=benchmarks/omeinsum/campaign.yaml python3 scripts/check_suite_corpus.py
```

The timing contract is frozen in the descriptor (`benchmarks/campaign.yaml`): median of 5
chronological calls per cell, 2 complete process sets — one whole rotation cycle over the
two declared engine rows — and at least 250 ms of untimed priming per cell, at 1 thread on
CPU 4 and 4 threads on CPUs 4-7 of the `zen5-cpu` profile. Cells are recorded under a
rotating engine order and the raw per-call samples are kept in the run directory.

`BIN_DIR/cpueinsum-bench` is the cargo artifact itself. The harness requires the instance
corpus on its command line, and the descriptor supplies it as
`measured.harness_args` (`--instances extern/tenferro-einsum-benchmark/data/instances`),
which the recorder appends to every `verify` and `run` invocation. So the manifest's
`binary.sha256` is the hash of the binary that was measured.

## The weekly hosted run (#28)

Once a week, `.github/workflows/benchmark-weekly-linux-cpu.yml` records the einsum suites on a
GitHub-hosted runner, inside the published CPU benchmark image
(`shinaoka/tenferro-bench-cpu`, pinned by digest). Its purpose is a cheap signal that the pinned
`cpueinsum-rs` revision still builds, verifies and measures on the instance corpus between the
manual recordings: `einsum-opt_size` and `einsum-opt_flops` on all three provider arms, under the
`gha-linux-cpu` profile.

**Quality level.** The profile is `role: development` and `pinned: true`
(`benchmarks/profiles.yaml`): the thread rows pin 1T to CPU 0 with observer CPUs 1-3 and 4T to
CPUs 0-3, and the protocol's idle gate does run — this arm is pinned, not best-effort. A hosted
runner is shared and noisy, and its VM exposes no `cpufreq`, so the power state of a row is
unobservable: the workflow sets `FBENCH_ALLOW_BOOST=1` only to suppress the recorder's refusal,
and the boost/governor state is not recorded (`run.yaml` has no boost key and `freq_khz` is
null).
The dedicated-host pages stay canonical; `gha-linux-cpu` rows are a coarse trend and are **never**
put in the same table or comparison as `zen5-cpu` or another dedicated-host profile.

**Schedule and runtime.** `37 18 * * 0` (Monday 03:37 JST), off-peak and not on the hour. The job
allows 350 minutes: the ~11 GB image pull alone is a few minutes, and the two suites × three arms
are recorded one cell at a time. Its own duration is on the run page; compare it with the timeout,
not with a number quoted here.

**Reading a run.**

* the job summary carries the image the run was taken in (the digest, which `run.yaml` has no
  field for);
* the `linux-cpu-benchmark-results-<run id>-attempt<n>` artifact (90 days) holds the raw run
  directories under `data/v2-results/` plus `_benchmark_artifact/image.txt` — `run.yaml` there has
  the host, thread environment, guard logs and raw samples for every cell;
* a failed collection uploads `linux-cpu-benchmark-diagnostics-<run id>-attempt<n>`
  (`data/v2-results/`, `result-v2/`, `target/`) and turns the run red, rather than publishing a
  thinner page.

**These runs publish nothing.** The recorder arms run with `--no-publish`, so nothing reaches
`main` and Pages from the weekly job; the raw bundle stays in the artifact and the numbers are
read from it. The `gha-linux-cpu` row of each provider arm's index
(`result-v2/cpueinsum/INDEX.md`, `result-v2/omeinsum/INDEX.md`,
`result-v2/tensoroperations/INDEX.md`) therefore reads `missing` until a run is ingested by
hand.

**Dispatching it by hand**, on `main`, optionally at a chosen `cpueinsum-rs` commit (default: the
pin in `pins/cpueinsum-rs.rev`):

```bash
gh workflow run benchmark-weekly-linux-cpu.yml --ref main
gh workflow run benchmark-weekly-linux-cpu.yml --ref main -f cpueinsum_ref=<sha>
```

The run appears under
[Actions](https://github.com/tensor4all/cpueinsum-benchmark/actions/workflows/benchmark-weekly-linux-cpu.yml).

## Grouped-GEMM route campaign (#18)

A second campaign, with its own descriptor, measures the routes of cpueinsum's `GroupedPlan` on
the grouped GEMM calls symtn issues in a real calculation (iTEBD + H_eff, U(1) and SU(2)):

| | |
|---|---|
| Descriptors | [`benchmarks/grouped-m4max/campaign.yaml`](benchmarks/grouped-m4max/campaign.yaml) — the aarch64 host `apple-m4max` (unpinned, Accelerate); [`benchmarks/grouped-xeon9242/campaign.yaml`](benchmarks/grouped-xeon9242/campaign.yaml) — the x86_64 host `xeon9242-cpu` (pinned, exclusive lg node, OpenBLAS) |
| Declarations | `benchmarks/grouped-<host>/suites/` — one suite per (capture, dtype, row set), generated by `scripts/gen_grouped_suite.py` |
| Reference revision | [`pins/cpueinsum-rs-grouped.rev`](pins/cpueinsum-rs-grouped.rev) — its own pin, at or after `1ca7431` |
| Corpus | [`pins/symtn-gemm-trace.rev`](pins/symtn-gemm-trace.rev) — `gemm-trace-corpus/` of Ryo-wtnb11/symtn-rs `trace/gemm-trace`, digest-checked; per-call summary in [`docs/grouped-gemm-corpus.md`](docs/grouped-gemm-corpus.md) (`scripts/grouped_corpus.py`) |
| Results | `result-v2/grouped-<host>/INDEX.md` — generated |

The M4 Max leg was recorded at the pin and is inconclusive: its declared A/A gate failed at every
width (https://github.com/tensor4all/cpueinsum-benchmark/issues/18#issuecomment-7089091981). Its descriptor and suites stay declared so the record of what was run is kept, but
no comparison uses them and its run data are not committed.

The Xeon 9242 leg was recorded at the same pin, all six suites in one exclusive job, and is
inconclusive too: its declared A/A gate passed at widths 1 and 4 and failed at widths 8 and 96 (#18),
and a failure at any width makes the whole host run inconclusive. The same rule applies: its
descriptor and suites stay declared, no comparison uses them and its run data are not committed.

The harness is `cpueinsum-replay` (`crates/cpueinsum-replay` of the measured checkout). Its
rows are `sequential`, `outer`, `auto` and `inner` (`cpueinsum::GroupedPlan` under that
`BatchStrategy`) and `blas` (`cpueinsum_blas::GroupedPlan` on the host's vendor, Accelerate on
macOS, OpenBLAS on Linux). A family is one call record of a capture, `<capture>:rNNN`.
Widths 1, 4 and 8 replay the host's 4-thread capture and full width (16 on the M4 Max, 96 on the
Xeon) its full-width capture; the descriptor says so in `--width-capture`. Each suite holds one dtype and one capture, because the recorder passes a
run's dtypes and widths to every population: mixing them would declare cells the harness can
only skip. The A/A is 5 process sets, one rotation cycle over the five rows.

```bash
./scripts/setup_extern_deps.sh
./scripts/build_for_cpueinsum_rev.sh extern/cpueinsum-rs-grouped target/pin-grouped.env cpueinsum-replay
export CAMPAIGN_DESCRIPTOR=benchmarks/grouped-m4max/campaign.yaml
python3 scripts/gen_grouped_suite.py --binary target/cpueinsum-rev/<rev12>/bin/cpueinsum-replay \
    --revision "$(git -C extern/cpueinsum-rs-grouped rev-parse HEAD)" \
    --capture itebd-heff-b705d809-t4 --dtype float64 \
    --out benchmarks/grouped-m4max/suites/grouped-m4max-t4-float64.yaml
python3 scripts/v2/record_run.py apple-m4max grouped-m4max-t4-float64
```

The x86_64 leg is the same with `CAMPAIGN_DESCRIPTOR=benchmarks/grouped-xeon9242/campaign.yaml`,
`--profile xeon9242-cpu` for the generator and `record_run.py xeon9242-cpu <suite>`, in an exclusive
job on a 96-core node. Its profile (campaign-toolkit `xeon9242-cpu`) pins widths 1, 4 and 8 to
NUMA node 0 and 96 to the whole node, and states the NUMA conditions: CPU affinity only, no
`numactl`, automatic NUMA balancing on. Its one vendor library is the stock OpenBLAS 0.3.15,
which is single-threaded, so `blas` is declared at width 1 only (decided on #18): the 4-thread
capture is a five-row width-1 suite (`-t4-w1-`, generated with `--widths 1`) and a four-row
width-4/8 suite (`-t4-w4-8-`), and the 96-thread suites have four rows too. The four-row suites
are recorded with `--aa 4`. Turbo cannot be switched off there, so every run sets
`FBENCH_ALLOW_BOOST=1` and its cells compare within that host only.

Campaign note: the Xeon's replay harness needs cpueinsum-rs#86
(`a044c22d92181e89a4e98a153a1e74994c3e1c27`) and cpueinsum-rs#87
(`04ff498ab7c854da30ee6f33c1feaf8be7ba8ed1`), both in the grouped pin. The host profile
(campaign-toolkit#85, merge `524561e`, the toolkit pin in `requirements.txt`) and the
route-campaign suites (#21, merge `8e037cf`) have landed.


It is not the library's per-PR suite. cpueinsum-rs keeps its own tests and gates; this
repository owns the campaign: the declarations, the pins, the run manifests, the index and
the published pages. It does not vendor the corpus, and it does not own the harness.
