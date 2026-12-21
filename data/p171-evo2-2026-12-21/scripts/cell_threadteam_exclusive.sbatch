#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -J p171-tt-excl
#SBATCH -o /home/shinaoka/work/p171-evo2-2026-12-21/logs/tt-exclusive-%j.log
set -euo pipefail

MODE="exclusive"
ROOT="$HOME/work/p171-evo2-2026-12-21"
RES="$ROOT/results/threadteam-125-${MODE}"
BIN="$ROOT/target-threadteam/release/threadteam-125-bench"
mkdir -p "$RES"

export PATH="$HOME/.cargo/bin:$PATH"
unset RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS
export CELL_NPROC="$(nproc)"

# Mandatory host guard: exits 2 without measuring if governor/boost/quiet-host fail.
bash "$ROOT/scripts/host_guard.sh" pre "$RES/guard-pre.json"

CSV="$RES/threadteam-125-${MODE}.csv"
rm -f "$CSV"

echo "=== threadteam-rs#125 cell: mode=${MODE} job=${SLURM_JOB_ID:-local} host=$(hostname) nproc=${CELL_NPROC} ==="
echo "threadteam_commit=$(git -C "$ROOT/repos/threadteam-rs" rev-parse HEAD)"
echo "rustc=$(rustc -V)"
echo "binary_sha256=$(sha256sum "$BIN" | awk '{print $1}')"

# A/A noise envelopes FIRST (aa0, aa1), then primary timed pass (meas), per slot count.
for SLOTS in 1 2 8; do
    case "$SLOTS" in
        1) PIN="0" ;;
        2) PIN="0-1" ;;
        8) PIN="0-7" ;;
    esac
    for PASS in aa0 aa1 meas; do
        taskset -c "$PIN" "$BIN" \
            --mode "$MODE" \
            --slots "$SLOTS" \
            --pass-label "$PASS" \
            --reps 9 \
            --prime-ms 250 \
            --target-sample-ms 2 \
            --pinned-cpus "$PIN" \
            --csv "$CSV"
    done
done

bash "$ROOT/scripts/host_guard.sh" post "$RES/guard-post.json"

python3 -c '
import json, pathlib, subprocess, os
root = pathlib.Path(os.environ["HOME"]) / "work/p171-evo2-2026-12-21"
res = root / "results/threadteam-125-exclusive"
meta = {
    "issue": "tensor4all/threadteam-rs#125",
    "mode": "exclusive",
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "threadteam_commit": subprocess.check_output(["git", "-C", str(root / "repos/threadteam-rs"), "rev-parse", "HEAD"], text=True).strip(),
    "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
    "binary_sha256": subprocess.check_output(["sha256sum", str(root / "target-threadteam/release/threadteam-125-bench")], text=True).split()[0],
    "guard_pre": json.loads((res / "guard-pre.json").read_text()),
    "guard_post": json.loads((res / "guard-post.json").read_text()),
    "csv": str(res / "threadteam-125-exclusive.csv"),
}
(res / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Wrote", res / "meta.json")
'
echo "=== DONE threadteam-125 ${MODE} ==="
