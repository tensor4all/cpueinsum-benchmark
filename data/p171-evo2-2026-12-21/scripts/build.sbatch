#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -J p171-build
#SBATCH -o /home/shinaoka/work/p171-evo2-2026-12-21/logs/build-%j.log
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS FBENCH_TARGET_CPU FBENCH_TARGET_FEATURES
export RUSTC_WRAPPER=""

ROOT="$HOME/work/p171-evo2-2026-12-21"
export CARGO_BUILD_JOBS="$(nproc)"

echo "host=$(hostname) nproc=$(nproc) job=${SLURM_JOB_ID:-local} rustc=$(rustc -V)"
echo "threadteam-rs=$(git -C "$ROOT/repos/threadteam-rs" rev-parse HEAD)"
echo "cpueinsum-rs=$(git -C "$ROOT/repos/cpueinsum-rs" rev-parse HEAD)"
echo "symtn-gemm-trace=$(git -C "$ROOT/repos/symtn-gemm-trace" rev-parse HEAD)"

# 1. Verify symtn-gemm-trace capture SHA-256 digests against corpus README.
CORPUS="$ROOT/repos/symtn-gemm-trace/gemm-trace-corpus"
for f in "$CORPUS"/*.jsonl.gz; do
    want="$(sed -n "s/^| \`$(basename "$f")\` |.*| \`\([0-9a-f]\{64\}\)\` |$/\1/p" "$CORPUS/README.md")"
    got="$(sha256sum "$f" | cut -c1-64)"
    if [[ -z "$want" || "$want" != "$got" ]]; then
        echo "ERROR: $f sha256=$got expected=${want:-none}" >&2
        exit 1
    fi
done
echo "symtn-gemm-trace digests verified OK"

# 2. Build threadteam-125-bench (release)
CARGO_TARGET_DIR="$ROOT/target-threadteam" cargo build \
    --manifest-path "$ROOT/threadteam-bench/Cargo.toml" \
    --release --bin threadteam-125-bench

# 3. Build cpueinsum-replay (release)
CARGO_TARGET_DIR="$ROOT/target-cpueinsum" cargo build \
    --manifest-path "$ROOT/repos/cpueinsum-rs/Cargo.toml" \
    --locked --release --bin cpueinsum-replay

echo "=== Binary SHA-256 ==="
sha256sum \
    "$ROOT/target-threadteam/release/threadteam-125-bench" \
    "$ROOT/target-cpueinsum/release/cpueinsum-replay"

echo "=== threadteam-125-bench verify ==="
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode shared --slots 1 --verify-only
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode shared --slots 2 --verify-only
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode shared --slots 8 --verify-only
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode exclusive --slots 1 --verify-only
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode exclusive --slots 2 --verify-only
"$ROOT/target-threadteam/release/threadteam-125-bench" --mode exclusive --slots 8 --verify-only

echo "=== cpueinsum-replay info ==="
"$ROOT/target-cpueinsum/release/cpueinsum-replay" info --threads 16
echo "=== /proc/cpuinfo vendor/family/model ==="
grep -E '^(vendor_id|cpu family|model|model name)' /proc/cpuinfo | head -n 4
echo "=== BUILD COMPLETE ==="
