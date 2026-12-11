#!/bin/sh
# Standalone harness entry point for the TensorOperations.jl arm.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then
    exec "$here/harness.sh"
fi
cmd=$1
shift
exec "$here/harness.sh" "$cmd" --arm tensoroperations "$@"
