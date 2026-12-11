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


def merge_diagnostics_into_verify_csv(
    verify_csv: str | pathlib.Path,
    *,
    diagnostics_csv: str | pathlib.Path | None = None,
    output_elements_by_family: Mapping[str, int] | None = None,
    full_tensor_below: int = 0,
) -> pathlib.Path:
    """Rewrite a census `verify-*.csv` so it carries all real-campaign columns.

    When `diagnostics_csv` (for example from `cpueinsum-bench verify --diagnostics-csv`)
    is provided, its measured scalar diagnostics (`sum_re`, `sum_sq`, `max_abs`,
    `weighted_re`) are merged into matching rows. No diagnostic values or tensor
    dumps are fabricated for rows that did not produce them.
    """
    verify_path = pathlib.Path(verify_csv)
    with open(verify_path, newline="") as handle:
        reader = csv.DictReader(handle)
        existing_fields = list(reader.fieldnames or [])
        rows = list(reader)

    extra_cols = [c for c in existing_fields if c not in VERIFY_HEADER]

    diag_by_key: dict[tuple[str, ...], dict[str, str]] = {}
    if diagnostics_csv is not None and pathlib.Path(diagnostics_csv).is_file():
        with open(diagnostics_csv, newline="") as handle:
            for drow in csv.DictReader(handle):
                key = (
                    drow.get("regime", ""),
                    drow.get("family", ""),
                    drow.get("dtype", ""),
                    drow.get("m", ""),
                    drow.get("n", ""),
                    drow.get("k", ""),
                    drow.get("batch", ""),
                    drow.get("row", ""),
                )
                diag_by_key[key] = drow

    enriched: list[dict[str, object]] = []
    for row in rows:
        out = dict(row)
        key = (
            row.get("regime", ""),
            row.get("family", ""),
            row.get("dtype", ""),
            row.get("m", ""),
            row.get("n", ""),
            row.get("k", ""),
            row.get("batch", ""),
            row.get("row", ""),
        )
        drow = diag_by_key.get(key)
        if drow and row.get("status") == "ok":
            out.setdefault("sum", drow.get("sum") or drow.get("sum_re", ""))
            out.setdefault("sum_sq", drow.get("sum_sq", ""))
            out.setdefault("max_abs", drow.get("max_abs", ""))
            out.setdefault("weighted", drow.get("weighted") or drow.get("weighted_re", ""))
        if output_elements_by_family and row.get("family") in output_elements_by_family:
            out.setdefault("output_elements", str(output_elements_by_family[row["family"]]))
        enriched.append(out)

    return write_verify_csv(
        verify_path,
        enriched,
        full_tensor_below=full_tensor_below,
        extra_columns=extra_cols,
    )
