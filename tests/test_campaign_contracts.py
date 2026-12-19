#!/usr/bin/env python3
"""Fast, deterministic contract tests for cpueinsum-benchmark (#2, #3, #18, real-campaign verify)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import pathlib
import stat
import statistics
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "julia"))

import gen_suite_from_census  # noqa: E402
import grouped_corpus  # noqa: E402
import verify_columns  # noqa: E402
from campaign_toolkit import declarations, diagnostics, timing_evidence  # noqa: E402

ALL_DESCRIPTORS = [
    "benchmarks/campaign.yaml",
    "benchmarks/omeinsum/campaign.yaml",
    "benchmarks/tensoroperations/campaign.yaml",
    "benchmarks/grouped-m4max/campaign.yaml",
    "benchmarks/grouped-xeon9242/campaign.yaml",
    "benchmarks/grouped-evo2/campaign.yaml",
]

REQUIRED_TIMED_COLUMNS = [
    "regime", "family", "dtype", "order", "m", "n", "k", "batch", "row", "threads",
    "total_ms", "per_item_us", "status", "note", "samples_ms",
    "rayon_threads", "vendor_threads", "case_m", "case_n", "case_k",
]

REQUIRED_VERIFY_COLUMNS = ("sum", "sum_sq", "max_abs", "weighted", "status", "tensor_file")


def _tiny_verify_row(values=(1.0, -2.0, 0.5, 3.0)) -> dict:
    """One `ok` verify-CSV row with real values (so the canonical diagnostics are computed)."""
    return {
        "regime": "omeinsum", "family": "tiny_dot_4", "dtype": "float64",
        "order": "", "m": "1", "n": "1", "k": "", "batch": "1",
        "row": "opt_size", "threads": "1", "status": "ok", "note": "",
        "_values": list(values),
    }


def _write_tiny_einsum_corpus(directory: pathlib.Path) -> None:
    """Two small deterministic einsum instances (one small < threshold, one larger)."""
    directory.mkdir(parents=True, exist_ok=True)
    instances = [
        {
            "name": "tiny_dot_4",
            "format_string": "i,i->",
            "shapes": [[4], [4]],
            "dtype": "float64",
            "paths": {
                "opt_size": {"path": [[0, 1]]},
                "opt_flops": {"path": [[0, 1]]},
            },
        },
        {
            "name": "tiny_mat_4x4",
            "format_string": "ij,jk->ik",
            "shapes": [[4, 3], [3, 4]],
            "dtype": "float64",
            "paths": {
                "opt_size": {"path": [[0, 1]]},
                "opt_flops": {"path": [[0, 1]]},
            },
        },
    ]
    for inst in instances:
        (directory / f"{inst['name']}.json").write_text(json.dumps(inst) + "\n")


JULIA_TIMING_HEADER = (
    "regime,family,dtype,order,m,n,k,batch,row,threads,status,note,"
    "total_ms,per_item_us,samples_ms,rayon_threads,vendor_threads,case_m,case_n,case_k"
)


def _julia_timing_row(samples, *, rayon_threads=None, vendor_threads=None):
    """One timing-CSV row exactly as `scripts/julia/einsum_runner.jl` prints an `ok` row.

    `samples_ms` is a bracketed comma list, so the field has to be quoted; unquoted, its numbers
    shift into `rayon_threads`/`vendor_threads` and the toolkit reads them as the observed thread
    budget.
    """
    total = statistics.median(samples)
    return [
        "omeinsum", "tiny_dot_4", "float64", "", "1", "1", "", "1",
        "opt_size", "1", "ok", "",
        f"{total:.9f}", f"{total * 1000.0:.9f}",
        "[" + ",".join(f"{value:.12f}" for value in samples) + "]",
        str(1 if rayon_threads is None else rayon_threads),
        str(1 if vendor_threads is None else vendor_threads),
        "2", "2", "1",
    ]


def _minimal_timing_manifest() -> dict:
    """The smallest manifest the timing-evidence validator accepts: one cell, one engine."""
    return {
        "timing_policy": {"repetitions": 3, "statistic": "median", "row_rotation_step": 1},
        "library": {"commit": "a" * 40, "dirty": False},
        "upstream": {"commit": "b" * 40, "dirty": False},
        "harness": {"commit": "c" * 40, "dirty": False},
        "toolkit": {"commit": "d" * 40, "dirty": False},
        "binary": {"path": "cpueinsum-bench", "sha256": "e" * 64},
        "run_spec": {
            "aa": 2,
            "dtypes": ["float64"],
            "engines": ["opt_size"],
            "populations": [
                {"regime": "omeinsum", "families": ["tiny_dot_4"], "n": [1], "batch": [1]}
            ],
        },
        "threads": {"counts": [1]},
        "verification_files": ["verify-cpueinsum-1t.csv"],
        "result_files": ["run0-cpueinsum-1t.csv", "run1-cpueinsum-1t.csv"],
    }


def _write_julia_timing_evidence(directory: pathlib.Path, *, rayon_threads=1, vendor_threads=1):
    """A one-cell timing-v2 run dir written the way the Julia runner writes its CSVs."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "verify-cpueinsum-1t.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "regime", "family", "dtype", "order", "m", "n", "k", "batch",
            "row", "threads", "status", "note",
        ])
        writer.writerow([
            "omeinsum", "tiny_dot_4", "float64", "", "1", "1", "", "1",
            "opt_size", "1", "ok", "",
        ])
    row = _julia_timing_row(
        (1.0, 2.0, 3.0), rayon_threads=rayon_threads, vendor_threads=vendor_threads
    )
    for name in ("run0-cpueinsum-1t.csv", "run1-cpueinsum-1t.csv"):
        with (directory / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(JULIA_TIMING_HEADER.split(","))
            writer.writerow(row)


def _write_tiny_grouped_capture(path: pathlib.Path) -> None:
    """Fixed symtn-gemm-trace/1 capture covering F64 strided runs, irregular jobs, and C64."""
    records = [
        {
            "kind": "provenance",
            "format": "symtn-gemm-trace/1",
            "symtn_commit": "0000000000000000000000000000000000000001",
            "symtn_base": "0000000000000000000000000000000000000000",
            "provider": "cpu-faer",
            "engine_threads": 4,
            "workload": "unit-test",
            "job_fields": grouped_corpus.EXPECTED_JOB_FIELDS,
            "layout": "column-major",
        },
        # Call 0: 3 jobs — first two form a constant-stride run of length 2, third differs in shape.
        {
            "kind": "call",
            "model": "u1_heisenberg",
            "chi_states": 64,
            "chi_multiplets": 64,
            "scalar": "f64",
            "step": "itebd.theta",
            "multiplicity": 2,
            "dtype": "F64",
            "ops": ["N", "N"],
            "alpha": [1.0, 0.0],
            "beta": [0.0, 0.0],
            "threads": 4,
            "runs": [2, 1],
            "jobs": [
                [0, 0, 0, 2, 2, 3, 2, 3, 2],
                [6, 6, 4, 2, 2, 3, 2, 3, 2],
                [12, 12, 8, 3, 2, 2, 3, 2, 3],
            ],
        },
        # Call 1: C64 single-job call with adjoint op.
        {
            "kind": "call",
            "model": "su2_heisenberg",
            "chi_states": 64,
            "chi_multiplets": 20,
            "scalar": "Complex64",
            "step": "heff.W1",
            "multiplicity": 1,
            "dtype": "C64",
            "ops": ["C", "N"],
            "alpha": [1.0, 0.0],
            "beta": None,
            "threads": 4,
            "runs": [],
            "jobs": [
                [0, 0, 0, 2, 2, 2, 2, 2, 2],
            ],
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")


class TestDeclarationsAndSplit(unittest.TestCase):
    def test_no_suite_declares_cross_arm_evidence_nothing_produces(self):
        """A suite may only declare evidence that exists: `verify.arms` needs committed CSVs.

        The toolkit's cross-arm join reads the other arm's `verify-*.csv` from
        `data/verify/<arm>/<suite>/` and refuses a missing or empty directory (there is no
        "nothing to compare, so it agrees"). No such file is committed at the current pins: the
        Rust arm's `--diagnostics-csv` carries the legacy SplitMix64 weight (no golden-gamma
        step, `weight(i-1)`), so it cannot fill the canonical `weighted` column, and the Julia
        arms' CSVs cannot be produced on every host that records this campaign. A suite that
        declared them would name a file the recorder always refuses, so the declaration is the
        bug; this test is what stops it coming back until the evidence does.

        When a run exists, the second half below is the rule: every non-self arm's `verify_dir`
        must exist, hold at least one `verify-*.csv`, and that file must carry the canonical
        columns the join keys on.
        """
        old_env = os.environ.get("CAMPAIGN_DESCRIPTOR")
        try:
            suite_count = 0
            for rel in ALL_DESCRIPTORS:
                os.environ["CAMPAIGN_DESCRIPTOR"] = rel
                problems = declarations.check(ROOT)
                self.assertEqual(problems, [], f"{rel} failed declarations: {problems}")

                desc = yaml.safe_load((ROOT / rel).read_text())
                self.assertTrue(
                    set(REQUIRED_TIMED_COLUMNS) <= set(desc["csv_columns"]),
                    f"{rel} csv_columns must remain a strict superset of {REQUIRED_TIMED_COLUMNS}",
                )
                suites = sorted((ROOT / desc["suites_dir"]).glob("*.yaml"))
                self.assertTrue(suites, f"{rel} has no suites")
                for suite_path in suites:
                    suite_count += 1
                    suite = yaml.safe_load(suite_path.read_text())
                    verify = suite.get("verify") or {}
                    self.assertNotIn(
                        "full_tensor_below", verify,
                        f"{suite_path} declares full_tensor_below, but no arm's verify writes "
                        f"the canonical dumps for this suite",
                    )
                    for arm in verify.get("arms") or []:
                        verify_dir = arm.get("verify_dir")
                        self.assertIsNotNone(
                            verify_dir,
                            f"{suite_path}: arm {arm['name']!r} has no verify_dir; only the arm "
                            f"being recorded may omit it",
                        )
                        directory = ROOT / verify_dir
                        self.assertTrue(
                            directory.is_dir(),
                            f"{suite_path}: verify_dir {verify_dir} does not exist, so the "
                            f"recorder refuses the suite; commit the other arm's CSV or drop "
                            f"the declaration",
                        )
                        csvs = sorted(directory.glob("verify-*.csv"))
                        self.assertTrue(
                            csvs, f"{suite_path}: verify_dir {verify_dir} holds no verify-*.csv"
                        )
                        with open(csvs[0], newline="") as handle:
                            header = next(csv.reader(handle))
                        for column in REQUIRED_VERIFY_COLUMNS + ("regime", "threads"):
                            self.assertIn(
                                column, header,
                                f"{suite_path}: {csvs[0].relative_to(ROOT)} has no {column!r} "
                                f"column, so the cross-arm join cannot key on it",
                            )
            self.assertEqual(suite_count, 20)
        finally:
            if old_env is None:
                os.environ.pop("CAMPAIGN_DESCRIPTOR", None)
            else:
                os.environ["CAMPAIGN_DESCRIPTOR"] = old_env

    def test_einsum_suites_split_by_strategy(self):
        opt_size = yaml.safe_load((ROOT / "benchmarks/suites/einsum-opt_size.yaml").read_text())
        opt_flops = yaml.safe_load((ROOT / "benchmarks/suites/einsum-opt_flops.yaml").read_text())
        self.assertEqual(opt_size["runs"][0]["engines"], ["opt_size"])
        self.assertEqual(opt_flops["runs"][0]["engines"], ["opt_flops"])
        self.assertEqual(list(opt_size["engines_doc"].keys()), ["opt_size"])
        self.assertEqual(list(opt_flops["engines_doc"].keys()), ["opt_flops"])
        # The Rust arm cannot fill the canonical schema at the pin (legacy weight, no dump), so the
        # cross-implementation claim is the harness's own `--reference-csv` check, not `verify.arms`.
        for suite in (opt_size, opt_flops):
            self.assertNotIn("verify", suite)
            self.assertEqual(suite["verify_args"][0], "--reference-csv")

    def test_julia_suites_declare_regime_equal_to_provider(self):
        """Each Julia suite's `populations[0].regime` must equal the arm's own provider.

        Two Julia arms are two implementations, not one `cpueinsum` population with different
        providers; asserting this per suite prevents the regime from regressing back to
        `cpueinsum` while CI stays green.
        """
        checked = 0
        for rel in (
            "benchmarks/omeinsum/campaign.yaml",
            "benchmarks/tensoroperations/campaign.yaml",
        ):
            desc = yaml.safe_load((ROOT / rel).read_text())
            suites = sorted((ROOT / desc["suites_dir"]).glob("*.yaml"))
            self.assertTrue(suites, f"{rel} has no suites")
            for suite_path in suites:
                checked += 1
                suite = yaml.safe_load(suite_path.read_text())
                populations = suite["runs"][0]["populations"]
                self.assertTrue(populations, f"{suite_path} has no populations")
                regime = populations[0]["regime"]
                for engine in suite["runs"][0]["engines"]:
                    provider = desc["engines"][engine]
                    self.assertEqual(
                        regime, provider,
                        f"{suite_path.relative_to(ROOT)}: populations[0].regime={regime!r} "
                        f"must equal the arm's provider {provider!r}",
                    )
                    self.assertEqual(
                        suite["engines_doc"][engine]["provider"], provider,
                        f"{suite_path.relative_to(ROOT)}: engines_doc[{engine!r}].provider "
                        f"must equal {provider!r}",
                    )
        self.assertEqual(checked, 4)

    def test_index_pages_boilerplate_matches_ci_enforcement(self):
        """Only descriptors checked by CI may claim CI checks their `INDEX.md`/`HISTORY.md`."""
        sys.path.insert(0, str(ROOT / "scripts" / "v2"))
        import gen_index as local_gen_index

        for rel in ALL_DESCRIPTORS:
            desc = yaml.safe_load((ROOT / rel).read_text())
            result_dir = ROOT / desc["result_dir"]
            in_ci = desc["id"] in local_gen_index.CI_CHECKED_DESCRIPTORS
            for name in ("INDEX.md", "HISTORY.md"):
                text = (result_dir / name).read_text()
                if in_ci:
                    self.assertIn("CI checks that", text, f"{rel} {name}")
                else:
                    self.assertNotIn("CI checks that", text, f"{rel} {name}")
                    self.assertIn("not yet\nenabled in CI", text, f"{rel} {name}")

    def test_gen_suite_builder_emits_no_verify_block(self):
        class FakeArgs:
            out = pathlib.Path("benchmarks/suites/einsum-opt_size.yaml")
            rows = ["opt_size"]
            dtypes = ["float64"]
            n = "1"
            batch = "1"

        rows = [
            {"family": "tiny_dot_4", "dtype": "float64", "threads": "1", "status": "ok"},
            {"family": "tiny_dot_4", "dtype": "float64", "threads": "4", "status": "ok"},
        ]
        suite, families, dtypes, threads = gen_suite_from_census.build_suite(FakeArgs(), rows)
        self.assertEqual(suite["id"], "einsum-opt_size")
        self.assertEqual(families, ["tiny_dot_4"])
        self.assertEqual(dtypes, ["float64"])
        self.assertEqual(threads, [1, 4])
        self.assertEqual(list(suite["engines_doc"].keys()), ["opt_size"])
        self.assertNotIn("verify", suite)
        self.assertNotIn("full_tensor_below", suite.get("verify_args") or [])


class TestDeclaredProductIsTheEnumeratedGrid(unittest.TestCase):
    """A suite's declared product must equal the grid its arm enumerates (issue #2)."""

    def _require_corpus(self) -> pathlib.Path:
        instances = ROOT / "extern/tenferro-einsum-benchmark/data/instances"
        if not instances.is_dir():
            self.skipTest("run scripts/setup_extern_deps.sh: the pinned corpus is not materialised")
        return instances

    def test_every_descriptor_declares_exactly_the_pinned_grid(self):
        import check_suite_corpus

        self._require_corpus()
        for rel in ALL_DESCRIPTORS:
            descriptor = ROOT / rel
            args = yaml.safe_load(descriptor.read_text())["measured"]["harness_args"]
            if "--width-capture" in args:
                corpus_dir = ROOT / args[args.index("--corpus-dir") + 1]
                if not corpus_dir.is_dir():
                    self.skipTest("run scripts/setup_extern_deps.sh: the captures are missing")
            self.assertEqual(check_suite_corpus.check(descriptor), [], rel)

    def test_a_family_the_arm_cannot_execute_is_a_failure(self):
        import check_suite_corpus

        instances = self._require_corpus()
        suite = {
            "id": "doctored",
            # str_mps_varying_inner_product_200 has no usable paths.opt_flops in the corpus.
            "family_groups": {"cpueinsum": ["bin_matmul_256", "str_mps_varying_inner_product_200"]},
            "runs": [{"engines": ["opt_flops"]}],
        }
        problems: list[str] = []
        check_suite_corpus.check_einsum_suites([suite], instances, problems)
        self.assertTrue(any("str_mps_varying_inner_product_200" in p for p in problems), problems)

    def test_check_einsum_suites_keys_float64_rule_on_arm(self):
        """Julia arms require float64; the Rust arm checks against the suite's declared dtypes."""
        import check_suite_corpus

        with tempfile.TemporaryDirectory() as tmp:
            corpus = pathlib.Path(tmp) / "instances"
            corpus.mkdir()
            inst = {
                "name": "tiny_c128_dot",
                "format_string": "i,i->",
                "shapes": [[4], [4]],
                "dtype": "complex128",
                "paths": {"opt_size": {"path": [[0, 1]]}},
            }
            (corpus / "tiny_c128_dot.json").write_text(json.dumps(inst) + "\n")
            suite = {
                "id": "einsum-c128",
                "family_groups": {"g": ["tiny_c128_dot"]},
                "runs": [{"engines": ["opt_size"], "dtypes": ["complex128"]}],
            }
            rust_problems: list[str] = []
            check_suite_corpus.check_einsum_suites([suite], corpus, rust_problems, arm="cpueinsum")
            self.assertEqual(rust_problems, [], rust_problems)

            for julia_arm in ("omeinsum", "tensoroperations"):
                julia_problems: list[str] = []
                check_suite_corpus.check_einsum_suites(
                    [suite], corpus, julia_problems, arm=julia_arm
                )
                self.assertTrue(
                    any("not float64" in p for p in julia_problems),
                    f"{julia_arm} must reject non-float64 instances: {julia_problems}",
                )

    def test_every_julia_suite_declares_only_executable_cells(self):
        import cells as julia_cells

        instances = self._require_corpus()
        for arm_dir in ("benchmarks/omeinsum/suites", "benchmarks/tensoroperations/suites"):
            for path in sorted((ROOT / arm_dir).glob("*.yaml")):
                suite = yaml.safe_load(path.read_text())
                declared = {f for g in suite["family_groups"].values() for f in g}
                for row in suite["runs"][0]["engines"]:
                    cells, dropped = julia_cells.select_cells(instances, row, declared)
                    self.assertEqual(dropped, {}, f"{path} declares cells paths.{row} cannot run")
                    self.assertEqual(set(cells), declared, path)
                self.assertEqual(list(suite["runs"][0]["dtypes"]), ["float64"], path)

    def test_runner_enumerates_the_same_grid_when_julia_is_available(self):
        """The other side of the rule: ask the runner itself (skipped without julia)."""
        import shutil
        import cells as julia_cells

        if shutil.which(os.environ.get("JULIA_BIN", "julia")) is None:
            self.skipTest("julia is not installed: the runner's own enumeration cannot be asked")
        instances = self._require_corpus()
        for arm_dir, script in [
            ("benchmarks/omeinsum/suites", "scripts/julia/harness-omeinsum.sh"),
            ("benchmarks/tensoroperations/suites", "scripts/julia/harness-tensoroperations.sh"),
        ]:
            for path in sorted((ROOT / arm_dir).glob("*.yaml")):
                suite = yaml.safe_load(path.read_text())
                declared = {f for g in suite["family_groups"].values() for f in g}
                for row in suite["runs"][0]["engines"]:
                    if row not in suite["engines_doc"]:
                        continue
                    probe = subprocess.run(
                        [str(ROOT / script), "cells", "--instances", str(instances),
                         "--rows", row, "--family", ",".join(sorted(declared))],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(probe.returncode, 0, probe.stderr[-2000:])
                    enumerated = {
                        line.split(",")[0] for line in probe.stdout.splitlines() if line.strip()
                    }
                    self.assertEqual(enumerated, declared, f"{path} vs {script} cells")


class TestJuliaArmsIsolation(unittest.TestCase):
    def test_missing_julia_emits_declared_skipped_rows_and_exits_non_zero(self):
        """A skipped row is an admission, not a measurement: the arm must exit non-zero.

        The CSV is still written, cell by cell, with `status=skipped` and the reason in `note` -
        that is the evidence a reader can check. What must not happen is what happened before:
        exit 0, so `record_run`'s "the CSV exists" path read an arm that measured nothing as a
        clean verify.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            corpus = tmp_path / "instances"
            _write_tiny_einsum_corpus(corpus)

            env = dict(os.environ)
            env["JULIA_BIN"] = "definitely-not-installed-julia-binary"
            env["PYTHON_BIN"] = sys.executable

            for arm, script in [
                ("omeinsum", ROOT / "scripts/julia/harness-omeinsum.sh"),
                ("tensoroperations", ROOT / "scripts/julia/harness-tensoroperations.sh"),
            ]:
                info = subprocess.run(
                    [str(script), "info", "--threads", "4"],
                    env=env, capture_output=True, text=True, check=True,
                )
                self.assertIn(f"provider={arm}", info.stdout)
                self.assertIn("provider_version=unavailable", info.stdout)

                run_csv = tmp_path / f"{arm}-run.csv"
                res_run = subprocess.run(
                    [
                        str(script), "run",
                        "--instances", str(corpus),
                        "--rows", "opt_size",
                        "--threads", "4",
                        "--regime", "cpueinsum",
                        "--csv", str(run_csv),
                    ],
                    env=env, capture_output=True, text=True,
                )
                self.assertEqual(
                    res_run.returncode, 3,
                    f"{arm} run measured nothing and must exit non-zero: {res_run.stderr}",
                )
                self.assertIn("measured no cell", res_run.stderr)
                with open(run_csv, newline="") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(set(REQUIRED_TIMED_COLUMNS), set(reader.fieldnames or []))
                    rows = list(reader)
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["status"], "skipped")
                    self.assertIn("julia not installed", row["note"])
                    self.assertEqual(row["samples_ms"], "")
                    self.assertEqual(row["rayon_threads"], "4")
                    self.assertEqual(row["vendor_threads"], "4")

                verify_csv = tmp_path / f"verify-{arm}-4t.csv"
                res_ver = subprocess.run(
                    [
                        str(script), "verify",
                        "--instances", str(corpus),
                        "--rows", "opt_size",
                        "--threads", "4",
                        "--regime", "cpueinsum",
                        "--full-tensor-below", "65536",
                        "--csv", str(verify_csv),
                    ],
                    env=env, capture_output=True, text=True,
                )
                self.assertEqual(res_ver.returncode, 3, res_ver.stderr)
                self.assertNotIn("all comparisons within tolerance", res_ver.stdout)
                with open(verify_csv, newline="") as handle:
                    reader = csv.DictReader(handle)
                    for col in REQUIRED_VERIFY_COLUMNS:
                        self.assertIn(col, reader.fieldnames or [])
                    vrows = list(reader)
                self.assertEqual(len(vrows), 2)
                for row in vrows:
                    self.assertEqual(row["status"], "skipped")
                    self.assertEqual(row["tensor_file"], "")
                self.assertFalse((tmp_path / "tensors").exists())

    def test_missing_package_isolated_per_arm_via_fake_julia(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            corpus = tmp_path / "instances"
            _write_tiny_einsum_corpus(corpus)

            # Fake julia where OMEinsum is importable, but TensorOperations is missing.
            fake_julia = tmp_path / "fake-julia"
            fake_julia.write_text(
                "#!/bin/sh\n"
                "case \"$*\" in\n"
                "  *TensorOperations*) exit 1 ;;\n"
                "  *pkgversion*) printf '0.9.4'; exit 0 ;;\n"
                "  *BLAS.get_config*) printf 'openblas'; exit 0 ;;\n"
                "  *\"import OMEinsum\"*) exit 0 ;;\n"
                "esac\n"
                "exit 0\n"
            )
            fake_julia.chmod(fake_julia.stat().st_mode | stat.S_IXUSR)

            env = dict(os.environ)
            env["JULIA_BIN"] = str(fake_julia)
            env["PYTHON_BIN"] = sys.executable

            # TensorOperations arm degrades cleanly to declared skipped rows.
            to_csv = tmp_path / "verify-to-1t.csv"
            to_res = subprocess.run(
                [
                    str(ROOT / "scripts/julia/harness-tensoroperations.sh"), "verify",
                    "--instances", str(corpus),
                    "--rows", "opt_flops",
                    "--threads", "1",
                    "--regime", "cpueinsum",
                    "--csv", str(to_csv),
                ],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(to_res.returncode, 3, to_res.stderr)
            with open(to_csv, newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["status"] == "skipped" for r in rows))
            self.assertTrue(all("missing Julia package TensorOperations" in r["note"] for r in rows))

            # Meanwhile OMEinsum arm `info` still reports its package version cleanly.
            om_info = subprocess.run(
                [str(ROOT / "scripts/julia/harness-omeinsum.sh"), "info", "--threads", "1"],
                env=env, capture_output=True, text=True, check=True,
            )
            self.assertIn("provider=omeinsum", om_info.stdout)
            self.assertIn("provider_version=0.9.4", om_info.stdout)

    def test_julia_runner_uses_canonical_splitmix64_constants(self):
        src = (ROOT / "scripts/julia/einsum_runner.jl").read_text()
        self.assertIn("0x9E3779B97F4A7C15", src)
        self.assertIn("state + SPLITMIX_GOLDEN", src)
        self.assertIn("0xBF58476D1CE4E5B9", src)
        self.assertIn("0x94D049BB133111EB", src)
        self.assertIn("BLAS.set_num_threads(threads)", src)
        self.assertIn("TensorOperations.tensorcontract", src)

    def test_julia_runner_thread_budget_fails_closed(self):
        """A budget the pools do not honour is a refusal, never a warning plus a clamped number.

        `JULIA_NUM_THREADS` and `BLAS.set_num_threads` can both be clamped (a host with fewer
        cores, a vendor library with a fixed thread limit). The runner used to `@warn` and then
        write the *requested* budget as `rayon_threads`; the row then claimed a thread count no
        pool ran with.
        """
        src = (ROOT / "scripts/julia/einsum_runner.jl").read_text()
        self.assertIn("thread budget: Julia runs", src)
        self.assertIn("thread budget: BLAS runs", src)
        self.assertNotIn('@warn "Julia runs', src)
        self.assertNotIn('@warn "BLAS runs', src)

    def test_julia_runner_quotes_samples_ms_in_timing_csv(self):
        """`samples_ms` is a bracketed comma list; unquoted it shifts the trailing columns.

        The toolkit reads the timing CSV with `csv.DictReader`, so an unquoted `[a,b,c]` put the
        sample numbers into `rayon_threads`/`vendor_threads` and the run failed validation with
        "observed thread budgets differ from requested 1".
        """
        src = (ROOT / "scripts/julia/einsum_runner.jl").read_text()
        self.assertIn(r',\"[%s]\",%d,%d,%d,%d,%d\n"', src)
        self.assertNotIn('%.9f,[%s],%d,%d', src)

    def test_timing_validator_accepts_the_julia_timing_csv(self):
        """A timing CSV built the way the runner writes it passes the toolkit's validator.

        The source-text guard above only pins the format string; this feeds the validator the CSV
        that string produces, quoted `samples_ms` and all, so a quoting regression fails here as
        an unreadable row rather than as a format string that still looks right.
        """
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "run"
            _write_julia_timing_evidence(run_dir)
            timing_evidence.validate(_minimal_timing_manifest(), run_dir)

    def test_timing_validator_rejects_an_unhonoured_thread_budget(self):
        """A well-formed row whose pools did not run the requested budget is a refusal.

        This is what the unquoted `samples_ms` looked like to the toolkit after the column shift:
        the row parsed, but `rayon_threads`/`vendor_threads` held sample numbers and no longer
        matched `threads`. Whichever pool reports the wrong budget has to fail validation.
        """
        for field in ("rayon_threads", "vendor_threads"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                run_dir = pathlib.Path(tmp) / "run"
                _write_julia_timing_evidence(run_dir, **{field: 2})
                with self.assertRaisesRegex(
                    ValueError, "observed thread budgets differ from requested 1"
                ):
                    timing_evidence.validate(_minimal_timing_manifest(), run_dir)

    def test_julia_runner_refuses_a_family_it_cannot_execute(self):
        """The runner's enumeration is the declaration's product, and a mismatch is an error.

        It used to `continue` on a missing `paths.<strategy>` entry and on a non-float64 dtype,
        so a suite could declare a cell that silently left the grid.
        """
        src = (ROOT / "scripts/julia/einsum_runner.jl").read_text()
        self.assertNotIn("haskey(paths, strategy) || continue", src)
        self.assertNotIn("dtype == \"float64\" || continue", src)
        self.assertIn("requested family/families cannot be executed", src)

    def test_emit_skipped_refuses_a_family_the_arm_cannot_execute(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            corpus = tmp_path / "instances"
            _write_tiny_einsum_corpus(corpus)
            out = tmp_path / "skip.csv"
            res = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/julia/emit_skipped.py"),
                    "--mode", "verify", "--instances", str(corpus),
                    "--strategy", "opt_size", "--threads", "1",
                    "--family", "tiny_dot_4,not_in_the_corpus",
                    "--reason", "julia not installed", "--csv", str(out),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)
            self.assertIn("not_in_the_corpus", res.stderr)
            self.assertFalse(out.exists(), "a refused request must not leave a shorter CSV behind")

    def test_emit_skipped_defaults_the_regime_to_the_arm(self):
        """Three arms measured under one `regime` is one population with three providers."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            corpus = tmp_path / "instances"
            _write_tiny_einsum_corpus(corpus)
            for arm in ("omeinsum", "tensoroperations"):
                out = tmp_path / f"{arm}.csv"
                res = subprocess.run(
                    [
                        sys.executable, str(ROOT / "scripts/julia/emit_skipped.py"),
                        "--mode", "verify", "--instances", str(corpus),
                        "--strategy", "opt_size", "--threads", "1",
                        "--family", "tiny_dot_4", "--arm", arm,
                        "--reason", "julia not installed", "--csv", str(out),
                    ],
                    capture_output=True, text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                with open(out, newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([r["regime"] for r in rows], [arm])

    def test_no_suite_declares_the_manual_grouped_verify_hook(self):
        """`scripts/grouped_corpus.py verify` is a manual tool; no suite may declare it."""
        src = (ROOT / "scripts/gen_grouped_suite.py").read_text()
        self.assertNotIn('"verify": {', src)
        self.assertNotIn("FULL_TENSOR_BELOW", src)
        for path in sorted((ROOT / "benchmarks").glob("grouped-*/suites/*.yaml")):
            suite = yaml.safe_load(path.read_text())
            self.assertNotIn("verify", suite, path)

    def test_missing_or_empty_verify_dir_is_refused_not_ok(self):
        """The cross-arm join must refuse a missing or empty `verify_dir` (never "nothing to compare")."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            mine = tmp_path / "mine"
            mine.mkdir()
            verify_columns.write_verify_csv(
                mine / "verify-omeinsum-1t.csv",
                [_tiny_verify_row()],
                full_tensor_below=0,
            )
            empty = tmp_path / "empty"
            empty.mkdir()
            for other, why in [
                (tmp_path / "does-not-exist", "does not exist"),
                (empty, "no verify-*.csv"),
            ]:
                with self.assertRaises(ValueError) as ctx:
                    diagnostics.compare_arms({"omeinsum": mine, "tensoroperations": other})
                self.assertIn(why, str(ctx.exception))


class TestRealCampaignVerifyColumnsAndDumps(unittest.TestCase):
    def test_threshold_gating_and_cross_arm_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            arm_a = tmp_path / "arm_a"
            arm_b = tmp_path / "arm_b"
            arm_bad = tmp_path / "arm_bad"

            small_vals = [1.25, -0.5, 2.0, 0.75]      # 4 elements < threshold 8 -> dumped
            edge_vals = [float(i) for i in range(8)]  # 8 elements == threshold 8 -> NOT dumped
            big_vals = [float(i) * 0.25 for i in range(12)]  # 12 > 8 -> NOT dumped

            def make_rows(s_vals, e_vals, b_vals):
                return [
                    {
                        "regime": "cpueinsum", "family": "small_4", "dtype": "float64",
                        "order": "", "m": "1", "n": "1", "k": "", "batch": "1",
                        "row": "opt_size", "threads": "1", "status": "ok", "note": "",
                        "_values": s_vals,
                    },
                    {
                        "regime": "cpueinsum", "family": "edge_8", "dtype": "float64",
                        "order": "", "m": "1", "n": "1", "k": "", "batch": "1",
                        "row": "opt_size", "threads": "1", "status": "ok", "note": "",
                        "_values": e_vals,
                    },
                    {
                        "regime": "cpueinsum", "family": "big_12", "dtype": "float64",
                        "order": "", "m": "1", "n": "1", "k": "", "batch": "1",
                        "row": "opt_size", "threads": "1", "status": "ok", "note": "",
                        "_values": b_vals,
                    },
                ]

            csv_a = verify_columns.write_verify_csv(
                arm_a / "verify-cpueinsum-1t.csv",
                make_rows(small_vals, edge_vals, big_vals),
                full_tensor_below=8,
            )
            verify_columns.write_verify_csv(
                arm_b / "verify-cpueinsum-1t.csv",
                make_rows(small_vals, edge_vals, big_vals),
                full_tensor_below=8,
            )
            # Permuted small_vals: same sum/sum_sq/max_abs, different weighted & full tensor!
            verify_columns.write_verify_csv(
                arm_bad / "verify-cpueinsum-1t.csv",
                make_rows(list(reversed(small_vals)), edge_vals, big_vals),
                full_tensor_below=8,
            )

            with open(csv_a, newline="") as handle:
                rows_a = list(csv.DictReader(handle))
            by_fam = {r["family"]: r for r in rows_a}
            for col in REQUIRED_VERIFY_COLUMNS:
                self.assertIn(col, by_fam["small_4"])
            # Only small_4 (< 8) gets a tensor dump; edge_8 (== 8) and big_12 (> 8) do not.
            self.assertTrue(by_fam["small_4"]["tensor_file"].endswith(".f64"))
            self.assertTrue((arm_a / by_fam["small_4"]["tensor_file"]).is_file())
            self.assertEqual(by_fam["edge_8"]["tensor_file"], "")
            self.assertEqual(by_fam["big_12"]["tensor_file"], "")
            self.assertEqual(len(list((arm_a / "tensors").glob("*.f64"))), 1)

            # Agreeing arms pass both full-tensor and scalar verification!
            ok_rec = diagnostics.compare_arms(
                {"cpueinsum": arm_a, "omeinsum": arm_b},
                full_tensor_below=8,
            )
            self.assertTrue(ok_rec["ok"], ok_rec)
            comp_by_fam = {c["key"]["family"]: c["comparison"] for c in ok_rec["cells"]}
            self.assertEqual(comp_by_fam, {"small_4": "full", "edge_8": "scalars", "big_12": "scalars"})

            # Permuted arm fails on `weighted` AND `full_tensor:index=0`!
            bad_rec = diagnostics.compare_arms(
                {"cpueinsum": arm_a, "bad": arm_bad},
                full_tensor_below=8,
            )
            self.assertFalse(bad_rec["ok"])
            small_cell = next(c for c in bad_rec["cells"] if c["key"]["family"] == "small_4")
            self.assertIn("weighted", small_cell["problems"])
            self.assertTrue(any(p.startswith("full_tensor:index=") for p in small_cell["problems"]))

    def test_dumps_are_gitignored_and_committed_verify_csvs_are_not(self):
        """The `.f64` dumps are never committed; `data/verify/<arm>/<suite>/` is the evidence."""
        for sample in ["tensors/a.f64", "run/tensors/x.f64", "dump.f64",
                       "data/verify/omeinsum/einsum-opt_size/tensors/a.f64"]:
            res = subprocess.run(
                ["git", "-C", str(ROOT), "check-ignore", "-q", sample],
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, f"{sample} should be gitignored")
        sample = "data/verify/omeinsum/einsum-opt_size/verify-omeinsum-1t.csv"
        res = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "-q", sample], capture_output=True,
        )
        self.assertEqual(
            res.returncode, 1,
            f"{sample} must be trackable: it is the cross-arm evidence the recorder joins on",
        )


class TestGroupedGemmCorpus(unittest.TestCase):
    def test_summary_strided_runs_verify_hook_and_fit_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            cap = tmp_path / "sample-t4.jsonl.gz"
            _write_tiny_grouped_capture(cap)

            prov, calls = grouped_corpus.load_capture(cap)
            self.assertEqual(prov["format"], "symtn-gemm-trace/1")
            self.assertEqual(len(calls), 2)

            s0 = grouped_corpus.summarize_call("sample-t4", 0, calls[0])
            self.assertEqual(s0["family"], "sample-t4:r000")
            self.assertEqual(s0["jobs"], 3)
            self.assertEqual(s0["distinct_geometries"], 2)
            self.assertEqual(s0["strided_runs"], [2, 1])
            self.assertEqual(s0["mkn_min"], 12)
            self.assertEqual(s0["mkn_max"], 12)
            self.assertEqual(s0["total_mkn"], 36)
            self.assertAlmostEqual(s0["largest_job_share"], 1.0 / 3.0)

            s1 = grouped_corpus.summarize_call("sample-t4", 1, calls[1])
            self.assertEqual(s1["dtype"], "complex128")
            self.assertEqual(s1["output_elements"], 8)  # 2x2 complex128 = 8 f64 scalars

            # Deterministic verify hook emits real-campaign columns + threshold-gated .f64 dumps.
            v_csv = tmp_path / "verify-grouped-1t.csv"
            grouped_corpus.verify_capture_to_csv(cap, v_csv, full_tensor_below=10)
            with open(v_csv, newline="") as handle:
                vrows = list(csv.DictReader(handle))
            self.assertEqual(len(vrows), 2)
            by_fam = {r["family"]: r for r in vrows}
            # Call 0 has 14 output elements (>= 10 -> no dump); Call 1 has 8 (< 10 -> dumped).
            self.assertEqual(by_fam["sample-t4:r000"]["output_elements"], "14")
            self.assertEqual(by_fam["sample-t4:r000"]["tensor_file"], "")
            self.assertEqual(by_fam["sample-t4:r001"]["output_elements"], "8")
            self.assertTrue(by_fam["sample-t4:r001"]["tensor_file"].endswith(".f64"))
            dumped = verify_columns.read_tensor(tmp_path / by_fam["sample-t4:r001"]["tensor_file"])
            self.assertEqual(len(dumped), 8)
            self.assertEqual(dumped, grouped_corpus.replay_call_reference(calls[1]))

            # Route-selection fit export joins timed CSV rows with corpus summaries.
            timed_csv = tmp_path / "run0-grouped-1t.csv"
            with open(timed_csv, "w", newline="") as handle:
                w = csv.DictWriter(
                    handle,
                    fieldnames=["family", "dtype", "row", "threads", "status", "total_ms", "route_observed"],
                )
                w.writeheader()
                w.writerow({
                    "family": "sample-t4:r000", "dtype": "float64", "row": "sequential",
                    "threads": "1", "status": "ok", "total_ms": "0.123", "route_observed": "Sequential",
                })
            fit = grouped_corpus.export_fit_dataset([timed_csv], tmp_path)
            self.assertEqual(fit["format"], "cpueinsum-grouped-fit/1")
            self.assertEqual(len(fit["records"]), 1)
            self.assertEqual(fit["records"][0]["strided_runs"], [2, 1])
            self.assertEqual(fit["records"][0]["total_mkn"], 36)


if __name__ == "__main__":
    unittest.main()
