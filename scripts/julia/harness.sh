#!/bin/sh
# Isolated Julia arm behind the harness CLI contract (OMEinsum.jl and TensorOperations.jl).
#
# Speaks the campaign recorder's harness CLI (`info`, `verify`, `run`) so pinning, idle
# guard, process sets, rotation and CSV schemas apply unchanged:
#
#   harness.sh info   [--arm omeinsum|tensoroperations] [--threads N]
#   harness.sh verify [--arm omeinsum|tensoroperations] --threads N --rows A[,B] \
#                     --regime R --csv PATH [--full-tensor-below N] [--reference-csv PATH] ...
#   harness.sh run    [--arm omeinsum|tensoroperations] --threads N --rows A[,B] \
#                     --regime R --csv PATH [--reps M --prime-ms MS] ...
#
# Isolation: each arm resolves its own Julia project (`scripts/julia` for OMEinsum.jl,
# `scripts/julia/tensoroperations` for TensorOperations.jl). If `julia` is absent or the
# arm's package is missing, every requested cell is emitted as a declared `skipped` row
# with the reason in `note` — never a crash.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
runner="$here/einsum_runner.jl"
skip_emitter="$here/emit_skipped.py"
julia_bin="${JULIA_BIN:-julia}"
python_bin="${PYTHON_BIN:-python3}"

arm="omeinsum"
instances=""
command=""
threads=1
rows="opt_size"
regime="cpueinsum"
family=""
csv=""
census_csv=""
diagnostics_csv=""
reference_csv=""
reps=5
prime_ms=250
full_tensor_below="${BENCH_FULL_TENSOR_BELOW:-0}"

if [ $# -eq 0 ]; then
    echo "usage: harness.sh info|verify|run [--arm omeinsum|tensoroperations] [flags]" >&2
    exit 2
fi
command=$1
shift

while [ $# -gt 0 ]; do
    case "$1" in
        --arm) arm=$2; shift 2 ;;
        --threads) threads=$2; shift 2 ;;
        --rows) rows=$2; shift 2 ;;
        --regime) regime=$2; shift 2 ;;
        --family) family=$2; shift 2 ;;
        --csv) csv=$2; shift 2 ;;
        --census-csv) census_csv=$2; shift 2 ;;
        --diagnostics-csv) diagnostics_csv=$2; shift 2 ;;
        --reference-csv) reference_csv=$2; shift 2 ;;
        --full-tensor-below) full_tensor_below=$2; shift 2 ;;
        --reps) reps=$2; shift 2 ;;
        --prime-ms) prime_ms=$2; shift 2 ;;
        --instances) instances=$2; shift 2 ;;
        # Declared by the campaign but fixed by the corpus instances.
        --n|--batch|--dtype|--order|--size|--engines|--rotate-rows|--statistic)
            shift 2 ;;
        *) echo "harness.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

case "$arm" in
    omeinsum)
        project="$here"
        pkg_name="OMEinsum"
        ;;
    tensoroperations)
        project="$here/tensoroperations"
        pkg_name="TensorOperations"
        ;;
    *)
        echo "harness.sh: unknown --arm '$arm' (expected omeinsum or tensoroperations)" >&2
        exit 2
        ;;
esac

have_julia=0
if command -v "$julia_bin" >/dev/null 2>&1; then
    have_julia=1
fi

case "$command" in
    info)
        version="unavailable"
        blas_cfg="unavailable"
        if [ "$have_julia" -eq 1 ]; then
            version=$("$julia_bin" --project="$project" -e "try import $pkg_name; print(pkgversion($pkg_name)) catch; print(\"unavailable\") end" 2>/dev/null || echo "unavailable")
            blas_cfg=$("$julia_bin" --project="$project" -e 'using LinearAlgebra: BLAS; print(BLAS.get_config())' 2>/dev/null || echo "unavailable")
        fi
        echo "harness=${arm}-jl"
        echo "provider=${arm}"
        echo "provider_version=${version}"
        echo "blas_config=${blas_cfg}"
        echo "threads=${threads}"
        ;;
    verify|run)
        [ -n "$csv" ] || { echo "harness.sh: $command needs --csv PATH" >&2; exit 2; }
        [ -n "$instances" ] || { echo "harness.sh: $command needs --instances DIR" >&2; exit 2; }

        pkg_ok=0
        skip_reason=""
        if [ "$have_julia" -eq 0 ]; then
            skip_reason="julia not installed"
        else
            if "$julia_bin" --project="$project" -e "import $pkg_name, JSON" >/dev/null 2>&1; then
                pkg_ok=1
            else
                skip_reason="missing Julia package $pkg_name"
            fi
        fi

        csv_dir=$(dirname "$csv")
        mkdir -p "$csv_dir"
        first=1
        first_diag=1
        for row in $(echo "$rows" | tr ',' ' '); do
            tmp=$(mktemp "$csv_dir/.julia-arm-tmp.XXXXXX")
            diag_tmp=""
            if [ "$pkg_ok" -eq 0 ]; then
                if [ -n "$family" ]; then
                    "$python_bin" "$skip_emitter" \
                        --mode "$command" --instances "$instances" --strategy "$row" \
                        --threads "$threads" --regime "$regime" --family "$family" \
                        --reason "$skip_reason" --csv "$tmp"
                else
                    "$python_bin" "$skip_emitter" \
                        --mode "$command" --instances "$instances" --strategy "$row" \
                        --threads "$threads" --regime "$regime" \
                        --reason "$skip_reason" --csv "$tmp"
                fi
            else
                set -- --arm "$arm" --mode "$command" --instances "$instances" \
                    --strategy "$row" --threads "$threads" --reps "$reps" \
                    --prime-ms "$prime_ms" --regime "$regime" \
                    --full-tensor-below "$full_tensor_below"
                if [ -n "$family" ]; then
                    set -- "$@" --family "$family"
                fi
                if [ "$command" = "verify" ]; then
                    set -- "$@" --verify-csv "$tmp"
                else
                    set -- "$@" --csv "$tmp"
                fi
                if [ -n "$diagnostics_csv" ]; then
                    diag_tmp=$(mktemp)
                    set -- "$@" --diagnostics-csv "$diag_tmp"
                fi
                if ! JULIA_NUM_THREADS="$threads" BENCH_FULL_TENSOR_BELOW="$full_tensor_below" \
                    "$julia_bin" --project="$project" "$runner" "$@" >&2; then
                    # Fail closed on execution errors unless the package itself is missing.
                    rm -f "$tmp" "$diag_tmp"
                    exit 1
                fi
            fi

            if [ $first -eq 1 ]; then
                cat "$tmp" > "$csv"
                first=0
            else
                tail -n +2 "$tmp" >> "$csv"
            fi
            rm -f "$tmp"

            if [ -n "$diag_tmp" ] && [ -f "$diag_tmp" ]; then
                if [ $first_diag -eq 1 ]; then
                    cat "$diag_tmp" > "$diagnostics_csv"
                    first_diag=0
                else
                    tail -n +2 "$diag_tmp" >> "$diagnostics_csv"
                fi
                rm -f "$diag_tmp"
            fi
        done

        if [ "$command" = "verify" ] && [ -n "$census_csv" ]; then
            mkdir -p "$(dirname "$census_csv")"
            cp "$csv" "$census_csv"
        fi

        if [ "$command" = "verify" ]; then
            if [ "$pkg_ok" -eq 0 ]; then
                echo "verify: $arm arm skipped ($skip_reason); declared skipped rows written to $csv"
            elif [ -n "$reference_csv" ]; then
                "$python_bin" - "$csv" "$reference_csv" <<'PY'
import sys
from campaign_toolkit import diagnostics

problems = diagnostics.compare_csvs(sys.argv[1], sys.argv[2])
if problems:
    for cell, prob in problems:
        print(f"MISMATCH {cell} {prob}")
    sys.exit(1)
print("all comparisons within tolerance")
PY
            else
                echo "verify: diagnostics written for $arm ($rows); the campaign compares them with the other arms"
            fi
        fi
        ;;
    *)
        echo "harness.sh: expected info, verify or run, got $command" >&2
        exit 2
        ;;
esac
