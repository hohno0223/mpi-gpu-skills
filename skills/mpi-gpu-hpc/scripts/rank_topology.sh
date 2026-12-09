#!/bin/bash
# Per-rank placement report: run under the same mpirun options as the application, e.g.
#   mpirun -np 8 --map-by ppr:1:numa --bind-to numa bash rank_topology.sh | sort -t= -k2 -n
# Prints host, allowed CPUs, NUMA domain, visible GPUs (PCI address and NUMA), the InfiniBand
# adapters on the rank's NUMA domain and UCX_NET_DEVICES. Read-only; needs no MPI library.
#
# SELECT_BY_LOCAL_RANK=1 first narrows ROCR_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES to entry
# <local rank> of the scheduler's list, as a per-rank wrapper would.
#
# AMD: rocminfo's BDF has no PCI domain (all MI300A APUs of a node appear as 02:00.0), so the APU
# is identified by UUID = KFD unique_id. Checked on MI300A nodes (2026-12). NVIDIA: prints what
# nvidia-smi reports; nvidia-smi ignores CUDA_VISIBLE_DEVICES, so compare the list by hand.
set -u
local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${SLURM_LOCALID:-${PMI_LOCAL_RANK:-?}}}}
world_rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-?}}}

if [[ ${SELECT_BY_LOCAL_RANK:-0} == 1 && $local_rank != "?" ]]; then
    for var in ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
        [[ -n ${!var:-} ]] || continue
        IFS=, read -r -a list <<< "${!var}"
        export "$var=${list[local_rank]:-none}"
    done
fi

cpus=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
first=${cpus%%[,-]*}
node_dir=$(compgen -G "/sys/devices/system/cpu/cpu$first/node*" | head -n1)
numa=${node_dir##*node}

hcas=
for dev in /sys/class/infiniband/*; do
    [[ -r $dev/device/numa_node && $(<"$dev/device/numa_node") == "$numa" ]] && hcas+=${hcas:+,}${dev##*/}
done

gpus= verdict=
if command -v rocminfo >/dev/null 2>&1; then
    ids=$(rocminfo 2>/dev/null | awk '/Uuid:.*GPU-/ {sub(/.*GPU-/, ""); print}')
    count=0 numas=
    for id in $ids; do
        count=$((count + 1)) bdf=? gnuma=?
        for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
            props=$(cat "$p" 2>/dev/null) || continue   # GPUs outside the allocation may be hidden
            uid=$(awk '$1=="unique_id" {print $2}' <<< "$props")
            [[ -n $uid && $(printf '%016x' "$uid") == "$id" ]] || continue
            loc=$(awk '$1=="location_id" {print $2}' <<< "$props")
            dom=$(awk '$1=="domain" {print $2}' <<< "$props")
            bdf=$(printf '%04x:%02x:%02x.%x' "$dom" $((loc >> 8 & 0xff)) $((loc >> 3 & 0x1f)) $((loc & 7)))
            gnuma=$(cat "/sys/bus/pci/devices/$bdf/numa_node" 2>/dev/null || echo ?)
        done
        gpus+=" gpu=$id@$bdf/numa$gnuma"
        numas+=" $gnuma"
    done
    verdict=MISMATCH
    [[ $count == 1 && $numas == " $numa" ]] && verdict=match
    verdict="visible=$count -> $verdict"
elif command -v nvidia-smi >/dev/null 2>&1; then
    while IFS=', ' read -r index uuid bus; do
        bdf=$(tr 'A-F' 'a-f' <<< "${bus#0000}")
        bdf=${bdf: -12}
        gnuma=$(cat "/sys/bus/pci/devices/$bdf/numa_node" 2>/dev/null || echo ?)
        gpus+=" gpu$index=$uuid@$bdf/numa$gnuma"
    done < <(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader 2>/dev/null)
    verdict="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
fi

echo "rank=$world_rank local=$local_rank host=$(hostname) cpus=$cpus numa=$numa" \
     "local_hcas=${hcas:-none} UCX_NET_DEVICES=${UCX_NET_DEVICES:-unset}" \
     "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset}$gpus $verdict"
