#!/usr/bin/env python3
"""Fast, deterministic contract tests for cpueinsum-benchmark (#2, #3, #18, real-campaign verify)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_suite_from_census  # noqa: E402
import grouped_corpus  # noqa: E402
import verify_columns  # noqa: E402
from campaign_toolkit import declarations, diagnostics  # noqa: E402

ALL_DESCRIPTORS = [
    "benchmarks/campaign.yaml",
    "benchmarks/omeinsum/campaign.yaml",
    "benchmarks/tensoroperations/campaign.yaml",
    "benchmarks/grouped-m4max/campaign.yaml",
    "benchmarks/grouped-xeon9242/campaign.yaml",
]

REQUIRED_TIMED_COLUMNS = [
    "regime", "family", "dtype", "order", "m", "n", "k", "batch", "row", "threads",
    "total_ms", "per_item_us", "status", "note", "samples_ms",
    "rayon_threads", "vendor_threads", "case_m", "case_n", "case_k",
]

REQUIRED_VERIFY_COLUMNS = ("sum", "sum_sq", "max_abs", "weighted", "status", "tensor_file")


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
    def test_all_campaign_descriptors_and_suite_verify_arms(self):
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
                    arms = verify.get("arms") or []
                    self.assertGreaterEqual(
                        len(arms), 1, f"{suite_path} must declare verify.arms"
                    )
                    self.assertIn(
                        "full_tensor_below", verify, f"{suite_path} must declare verify.full_tensor_below"
                    )
                    self.assertGreater(verify["full_tensor_below"], 0)
            self.assertEqual(suite_count, 16)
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
        arm_names_size = [a["name"] for a in opt_size["verify"]["arms"]]
        self.assertEqual(arm_names_size, ["cpueinsum", "omeinsum", "tensoroperations"])

    def test_gen_suite_builder_emits_strategy_and_verify_arms(self):
        class FakeArgs:
            out = pathlib.Path("benchmarks/suites/einsum-opt_size.yaml")
            rows = ["opt_size"]
            dtypes = ["float64"]
            n = "1"
            batch = "1"
            full_tensor_below = 65536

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
        self.assertEqual(suite["verify"]["full_tensor_below"], 65536)
        self.assertEqual(
            [a["name"] for a in suite["verify"]["arms"]],
            ["cpueinsum", "omeinsum", "tensoroperations"],
        )


class TestJuliaArmsIsolation(unittest.TestCase):
    def test_missing_julia_emits_declared_skipped_rows_without_crashing(self):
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
                    env=env, capture_output=True, text=True, check=True,
                )
                self.assertEqual(res_run.returncode, 0)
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
                    env=env, capture_output=True, text=True, check=True,
                )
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
            subprocess.run(
                [
                    str(ROOT / "scripts/julia/harness-tensoroperations.sh"), "verify",
                    "--instances", str(corpus),
                    "--rows", "opt_flops",
                    "--threads", "1",
                    "--regime", "cpueinsum",
                    "--csv", str(to_csv),
                ],
                env=env, capture_output=True, text=True, check=True,
            )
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

    def test_dumps_are_gitignored(self):
        for sample in ["data/verify/omeinsum/foo.csv", "tensors/a.f64", "run/tensors/x.f64", "dump.f64"]:
            res = subprocess.run(
                ["git", "-C", str(ROOT), "check-ignore", "-q", sample],
                capture_output=True,
            )
            self.assertEqual(res.returncode, 0, f"{sample} should be gitignored")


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
