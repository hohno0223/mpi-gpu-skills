#!/bin/bash
# Per-rank wrapper for Julia MPI jobs: put it between the launcher and julia,
#   mpirun ... rank_wrapper.sh julia --project=<env> app.jl
# Settings that differ per rank must be made here, just before exec, not in the job script:
# some batch systems reset variables (device masks, network devices) in every new bash through
# BASH_ENV, and the launcher must not forward one node's values to the others.
#
# Environment it reads (all optional except where noted):
#   GPU_BACKEND=cuda|amdgpu   pick one device of the scheduler's mask by node-local rank
#                             (unset: leave the masks alone)
#   SELECT_LOCAL_HCA=1        restrict UCX to the InfiniBand adapter in the rank's NUMA domain;
#                             if UCX_NET_DEVICES is already set, the adapter must be listed there
#   JOB_JULIA_DEPOT=<path>    becomes JULIA_DEPOT_PATH (an alias survives login scripts that set it)
#   KEEP_CORE_DUMPS=1         keep core dumps (default: off; one Julia core is about 1 GB)
#   RANK_WRAPPER_VERBOSE=1    print the per-rank settings to stderr
set -euo pipefail

fail() { printf 'rank %s on %s: %s\n' "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-?}}" "$(hostname)" "$*" >&2; exit 2; }

local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-}}}}
[[ -n $local_rank ]] || fail 'no node-local rank variable from the launcher'

pick() {  # pick VAR: keep the local_rank-th entry of a comma-separated mask, or local_rank itself if unset
    local var=$1 list
    if [[ -n ${!var:-} ]]; then
        IFS=, read -r -a list <<< "${!var}"
        [[ -n ${list[local_rank]:-} ]] || fail "$var=${!var} has no entry for local rank $local_rank"
        export "$var=${list[local_rank]}"
    else
        export "$var=$local_rank"
    fi
}
case ${GPU_BACKEND:-} in
    cuda) pick CUDA_VISIBLE_DEVICES ;;
    amdgpu) pick ROCR_VISIBLE_DEVICES ;;
    '') ;;
    *) fail "GPU_BACKEND must be cuda or amdgpu, got $GPU_BACKEND" ;;
esac

if [[ ${SELECT_LOCAL_HCA:-0} == 1 ]]; then
    cpus=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    cpu=${cpus%%[,-]*}
    numa_paths=(/sys/devices/system/cpu/cpu"$cpu"/node[0-9]*)
    [[ -d ${numa_paths[0]} ]] || fail "no NUMA node for CPU $cpu"
    numa=${numa_paths[0]##*node}
    hca=
    for entry in /sys/class/infiniband/*; do
        [[ -r $entry/device/numa_node && $(<"$entry/device/numa_node") == "$numa" ]] || continue
        hca=${entry##*/}; break
    done
    [[ -n $hca ]] || fail "no InfiniBand adapter in NUMA domain $numa (is the rank bound to a NUMA domain?)"
    if [[ -n ${UCX_NET_DEVICES:-} && ,$UCX_NET_DEVICES, != *,$hca:1,* ]]; then
        fail "adapter $hca:1 is not in UCX_NET_DEVICES=$UCX_NET_DEVICES"
    fi
    export UCX_NET_DEVICES=$hca:1
fi

[[ -n ${JOB_JULIA_DEPOT:-} ]] && export JULIA_DEPOT_PATH=$JOB_JULIA_DEPOT
[[ ${KEEP_CORE_DUMPS:-0} == 1 ]] || ulimit -c 0

if [[ ${RANK_WRAPPER_VERBOSE:-0} == 1 ]]; then
    printf 'rank %s local %s host %s CUDA_VISIBLE_DEVICES=%s ROCR_VISIBLE_DEVICES=%s UCX_NET_DEVICES=%s\n' \
        "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-?}}" "$local_rank" "$(hostname)" "${CUDA_VISIBLE_DEVICES:-unset}" \
        "${ROCR_VISIBLE_DEVICES:-unset}" "${UCX_NET_DEVICES:-unset}" >&2
fi
exec "$@"
