#!/usr/bin/env python3
"""Real-campaign `verify-*.csv` schema and row-major full-tensor dump helpers.

Every `verify-*.csv` emitted by this campaign carries a strict superset of the
historical 12-column census header:

    regime,family,dtype,order,m,n,k,batch,row,threads,status,note,
    sum,sum_sq,max_abs,weighted,tensor_file,output_elements

The four scalar diagnostics (`sum`, `sum_sq`, `max_abs`, `weighted`) and the
row-major IEEE-754 little-endian `.f64` full-tensor dumps (emitted strictly when
`full_tensor_below > 0` and `output_elements < full_tensor_below`) implement the
exact contract of `campaign_toolkit.diagnostics` (SplitMix64 weights, relative
tolerance 1e-9, entry-wise rtol 1e-8 / atol 1e-10).

Which arms can fill that schema at the current pins, and therefore which suites may
declare `verify.arms` / `verify.full_tensor_below`:

* `omeinsum` / `tensoroperations` (`scripts/julia/einsum_runner.jl`): all four scalars
  under the canonical weight, plus the gated `.f64` dumps, so they could be the two arms
  of a cross-arm comparison. No suite declares one: `compare_arms` also needs both arms'
  `verify-*.csv` committed under `data/verify/<arm>/<suite>/`, and none is (the Julia arms
  cannot be run on every host that records this campaign). Declare the join together with
  the two CSVs, never before them.
* `cpueinsum` (`cpueinsum-bench` at `pins/cpueinsum-rs.rev`): **no** canonical columns.
  Its `verify --diagnostics-csv` writes `sum_re,sum_im,sum_sq,max_abs,weighted_re,weighted_im`
  under `diagnostics.rs::weight`, which is the SplitMix64 finaliser applied to
  `i*golden` *without* the golden-gamma step, i.e. the toolkit's `weight(i-1)`, not
  `weight(i)`; on any output whose values depend on the index the weighted sum
  therefore differs from the contract by O(1) (on `[1,-2,0.5,3]`: 2.95 canonical
  against -1.47 legacy). It emits no tensor dump at all. So its evidence is the
  in-binary `verify --reference-csv` check against `data/reference/omeinsum-*.csv`
  (same legacy weight on both sides), never this schema. There is deliberately no
  helper here that relabels the legacy weighted sum as `weighted`: it would compare
  two different quantities.
* `cpueinsum-replay` at `pins/cpueinsum-rs-grouped.rev`: neither, so the grouped
  suites declare no `verify` block.
"""
from __future__ import annotations

import csv
import math
import pathlib
import re
import struct
from typing import Iterable, Mapping, Sequence

CENSUS_HEADER = (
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
)

REAL_CAMPAIGN_COLUMNS = (
    "sum",
    "sum_sq",
    "max_abs",
    "weighted",
    "tensor_file",
    "output_elements",
)

VERIFY_HEADER = CENSUS_HEADER + REAL_CAMPAIGN_COLUMNS

DEFAULT_FULL_TENSOR_BELOW = 65536

try:
    from campaign_toolkit import diagnostics as _tk_diag

    splitmix64 = _tk_diag.splitmix64
    weight = _tk_diag.weight
    compute_diagnostics = _tk_diag.diagnostics
    write_tensor = _tk_diag.write_tensor
    read_tensor = _tk_diag.read_tensor
except ModuleNotFoundError:  # pragma: no cover - fallback when toolkit is not on sys.path
    _MASK = (1 << 64) - 1
    _GOLDEN = 0x9E3779B97F4A7C15

    def splitmix64(state: int) -> int:
        z = (state + _GOLDEN) & _MASK
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def weight(i: int) -> float:
        return (splitmix64((i * _GOLDEN) & _MASK) >> 11) * 2.0**-53

    def compute_diagnostics(values: Iterable[float]) -> dict[str, float]:
        total = total_sq = weighted = 0.0
        biggest = 0.0
        for i, x in enumerate(values):
            total += x
            total_sq += x * x
            weighted += weight(i) * x
            biggest = max(biggest, abs(x))
        return {"sum": total, "sum_sq": total_sq, "max_abs": biggest, "weighted": weighted}

    def write_tensor(path: str | pathlib.Path, values: Sequence[float]) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        floats = [float(x) for x in values]
        p.write_bytes(struct.pack(f"<{len(floats)}d", *floats))

    def read_tensor(path: str | pathlib.Path) -> list[float]:
        raw = pathlib.Path(path).read_bytes()
        if len(raw) % 8 != 0:
            raise ValueError(f"{path}: byte length {len(raw)} is not a multiple of 8")
        return list(struct.unpack(f"<{len(raw) // 8}d", raw))


_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(value: object) -> str:
    return _SAFE_TOKEN.sub("__", str(value or "").strip()) or "none"


def tensor_relpath(row: Mapping[str, object]) -> str:
    """Deterministic relative path (`tensors/<slug>.f64`) beside `verify-*.csv`."""
    parts = [
        _slug(row.get("regime", "")),
        _slug(row.get("family", "")),
        _slug(row.get("dtype", "")),
        _slug(row.get("row", "")),
        f"{_slug(row.get('threads', '1'))}t",
    ]
    return f"tensors/{'-'.join(parts)}.f64"


def format_scalar(value: float | str | None) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    f = float(value)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    return f"{f:.17e}"


def write_verify_csv(
    path: str | pathlib.Path,
    rows: Sequence[Mapping[str, object]],
    *,
    full_tensor_below: int = 0,
    extra_columns: Sequence[str] = (),
) -> pathlib.Path:
    """Write a real-campaign `verify-*.csv` and optional row-major `.f64` dumps.

    Each entry in `rows` is a mapping of CSV fields. If an `ok` row includes
    `"_values"` (a flat row-major sequence of floats computed by the arm itself),
    this computes `sum`, `sum_sq`, `max_abs`, `weighted` and `output_elements`
    from those values, and writes a little-endian `.f64` dump under
    `<csv_dir>/tensors/` strictly when `full_tensor_below > 0` and
    `len(values) < full_tensor_below`. Otherwise `tensor_file` is left empty and
    no dump file is created.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(VERIFY_HEADER) + [c for c in extra_columns if c not in VERIFY_HEADER]

    prepared: list[dict[str, str]] = []
    for raw in rows:
        entry = {col: "" for col in fieldnames}
        for col in fieldnames:
            if col in raw and raw[col] is not None:
                entry[col] = str(raw[col])

        values = raw.get("_values")
        status = entry.get("status", "")
        if values is not None and status == "ok":
            flat = [float(x) for x in values]
            diag = compute_diagnostics(flat)
            entry["sum"] = format_scalar(diag["sum"])
            entry["sum_sq"] = format_scalar(diag["sum_sq"])
            entry["max_abs"] = format_scalar(diag["max_abs"])
            entry["weighted"] = format_scalar(diag["weighted"])
            entry["output_elements"] = str(len(flat))
            if full_tensor_below > 0 and len(flat) < full_tensor_below:
                rel = tensor_relpath(entry)
                write_tensor(out_path.parent / rel, flat)
                entry["tensor_file"] = rel
            else:
                entry["tensor_file"] = ""
        elif status != "ok":
            entry["sum"] = ""
            entry["sum_sq"] = ""
            entry["max_abs"] = ""
            entry["weighted"] = ""
            entry["tensor_file"] = ""
        else:
            for col in ("sum", "sum_sq", "max_abs", "weighted"):
                if col in raw and raw[col] not in (None, ""):
                    entry[col] = format_scalar(raw[col])
            if full_tensor_below <= 0:
                entry["tensor_file"] = ""

        prepared.append(entry)

    with open(out_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prepared)
    return out_path


