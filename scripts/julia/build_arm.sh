#!/usr/bin/env bash
# Prepare a Julia provider arm for `campaign_toolkit.record_run`.
#
#   build_arm.sh <corpus-dir> <out-var-file> <binary>
#
# Unlike the Rust harnesses, the Julia arm scripts live in `scripts/julia/` inside this
# repository and are pinned by `scripts/julia/Manifest.toml` (OMEinsum.jl) or
# `scripts/julia/tensoroperations/Manifest.toml` (TensorOperations.jl). This script records
# the pinned checkout identity and points `BIN_DIR` at `scripts/julia/`.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
CORPUS_DIR="$(cd "${1:?corpus checkout required}" && pwd -P)"
OUT_FILE="${2:?output variable file required}"
BINARY="${3:?arm binary name required}"

BIN_DIR="$PROJECT_DIR/scripts/julia"
[[ -x "$BIN_DIR/$BINARY" ]] || {
    echo "ERROR: $BIN_DIR/$BINARY is missing or not executable" >&2
    exit 1
}

rev="$(git -C "$CORPUS_DIR" rev-parse HEAD)"
dirty=false
[[ -z "$(git -C "$CORPUS_DIR" status --porcelain --untracked-files=no)" ]] || dirty=true
FEATURES="${BENCH_FEATURES:-}"

{
    printf 'JULIA_ARM_REV=%q\n' "$rev"
    printf 'JULIA_ARM_DIRTY=%q\n' "$dirty"
    printf 'JULIA_ARM_DIR=%q\n' "$CORPUS_DIR"
    printf 'BIN_DIR=%q\n' "$BIN_DIR"
    printf 'BUILD_FEATURES=%s\n' "$FEATURES"
} > "$OUT_FILE"
echo "prepared Julia arm $BINARY against corpus $rev (dirty=$dirty)" >&2
