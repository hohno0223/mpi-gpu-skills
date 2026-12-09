#!/bin/bash
# Is CUDA-aware MPI from Julia really using GPUDirect RDMA?
# Run inside a 2-node allocation (one GPU rank per node) after loading the MPI module.
# Usage: JULIA=/path/to/julia PROJECT=/path/to/env MPIRUN_HOSTS="<hostfile/launcher options>" \
#        bash gdr_check.sh OUTDIR
set -u
OUT=${1:?OUTDIR}; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
JULIA=${JULIA:-julia}; PROJECT=${PROJECT:?set PROJECT to a Julia env with CUDA and MPI}
read -r -a HOSTS <<< "${MPIRUN_HOSTS:-}"
export UCX_ERROR_SIGNALS=${UCX_ERROR_SIGNALS:-ILL,BUS,FPE}

echo "== host $(hostname)  $(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "== kernel modules"; lsmod 2>/dev/null | grep -E '^(nvidia_peermem|nv_peer_mem|gdrdrv) ' || echo "(none listed)"
ls -l /dev/gdrdrv 2>&1
echo "== UCX"; ucx_info -v | head -2
ucx_info -d 2>/dev/null | grep -E 'Transport:|Device:' | paste - - | sed 's/#//g' | sort -u
echo "== MPI"; mpirun --version 2>&1 | head -1

run() {  # run LABEL POOL
    local label=$1 pool=$2
    echo; echo "== $label (JULIA_CUDA_MEMORY_POOL=$pool)"
    JULIA_CUDA_MEMORY_POOL=$pool UCX_PROTO_INFO=y timeout --signal=TERM --kill-after=15 600 \
        mpirun "${HOSTS[@]}" -np 2 --map-by ppr:1:node --bind-to none \
        -x PATH -x LD_LIBRARY_PATH -x JULIA_DEPOT_PATH -x UCX_ERROR_SIGNALS -x UCX_PROTO_INFO \
        -x JULIA_CUDA_MEMORY_POOL \
        "$JULIA" --startup-file=no --project="$PROJECT" "$HERE/mpi_bw.jl" > "$OUT/$label.log" 2>&1
    echo "rc=$?"
    grep -E 'per-direction|cuda-aware' "$OUT/$label.log"
    # UCX_PROTO_INFO prints one table per message type; the header names the memory type
    # ("from cuda/GPU0" or "from cuda-managed/GPU0") and the rows below it the chosen protocol.
    local table
    table=$(awk '/tag_send.*from cuda/ {n = 6} n-- > 0' "$OUT/$label.log" | sed 's/^\[[^]]*\] \[[^]]*\] *//')
    echo "-- UCX protocols for messages sent from GPU memory (first table):"
    printf '%s\n' "$table" | head -6
    if printf '%s\n' "$table" | grep -q 'zero-copy read from remote'; then
        echo "verdict: GPUDirect RDMA (zero-copy) for GPU buffers"
    elif grep -q 'from cuda-managed' "$OUT/$label.log"; then
        echo "verdict: GPU buffers seen as cuda-managed and staged through host (cuda_copy, frag); try JULIA_CUDA_MEMORY_POOL=none"
    else
        echo "verdict: unclear; read $OUT/$label.log"
    fi
}
run pool_default cuda
run pool_none none
