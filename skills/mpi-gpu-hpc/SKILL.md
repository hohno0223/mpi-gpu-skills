---
name: mpi-gpu-hpc
license: MIT (see LICENSE)
description: Field-tested, language-independent guidance for MPI programs that use GPUs (or AMD APUs) on multi-node clusters — checking which CPU cores, GPU and network adapter (HCA/NIC) each rank really uses, telling intra-node from inter-node and point-to-point from collective problems, finding out whether GPU buffers go GPU-direct or through host memory, choosing UCX network devices and transports, and measuring and reporting scaling with job-to-job error bars. Use it whenever someone says an MPI+GPU job "got slow on 2 nodes", "only collectives crash with GPU buffers", "pinning the HCA made it slower", asks whether CUDA-aware / ROCm-aware MPI or GPUDirect RDMA is really used, sees MPI_Init hang, or plans strong/weak scaling runs — whatever the language (C, C++, Fortran, Python, Julia).
---

# MPI + GPU on HPC clusters: placement, transfer paths, measurement

These notes come from running a halo-exchange stencil code (lattice-QCD Dirac operators) on three
GPU systems in 2026: 1× H100 PCIe per node (Open MPI 5.0.10, UCX 1.19.1), 1× GH200 per node
(HPC-X 2.25.1 = Open MPI 4.1.9a1, UCX 1.21.0) and 4× MI300A APUs per node (Open MPI 5.0.10, UCX 1.19.0),
all on InfiniBand NDR. Every finding carries the software it was seen with, because many depend on
the MPI and UCX versions. Treat them as "check this first", not as laws.

Julia-specific problems (MPI.jl, CUDA.jl/AMDGPU.jl, GC signals, depots) are in the companion skill
`julia-mpi-gpu`. This skill does not depend on a particular cluster: the systems are named only by
hardware, and site-specific rules (queues, modules, budgets) belong to your centre's documentation.

## First, in this order

1. **Record the stack**: MPI (`mpirun --version`), UCX (`ucx_info -v`), driver (`nvidia-smi` /
   `rocm-smi`), compiler or language runtime, and the scheduler request. Put it next to every result.
2. **Check placement per rank** with `scripts/rank_topology.sh` under the same `mpirun` options as
   the application (§1). Wrong placement makes every later measurement meaningless.
3. **Run a smoke test** with a GPU buffer in a point-to-point exchange and in each collective the
   code uses (at least `MPI_Allreduce` and `MPI_Bcast`), at a small (4 KB) and a large (32 MiB) size,
   on 1 node and on 2 nodes (§4).
4. Only then measure performance (§2, §3, `references/benchmarking.md`).

## Triage

| Symptom | Likely cause | Section |
|---|---|---|
| GPU time 4–7× slower under `mpirun` than alone, bimodal samples | GPU rank bound to one CPU core | §1 |
| GPU missing (`CUDA_ERROR_NO_DEVICE`) only on the 2nd+ node | A per-node variable (GPU UUID list) forwarded to all nodes | §1 |
| Several ranks per node use the same GPU | No per-rank device selection | §1 |
| GPU-buffer bandwidth well below the link, host buffers fine | GPU buffers staged through host (allocator type, missing GDR) | §2 |
| Point-to-point with GPU buffers works, a collective (`MPI_Allreduce`, `MPI_Bcast`) crashes (SIGBUS/SIGSEGV) | A collective component or protocol does CPU-side work on GPU memory | §4 |
| Ranks of a small GPU request land on different nodes | The scheduler split the request; ask it to pack | §1 |
| Restricting each rank to its nearest HCA made it slower | The restriction changed which UCX transport carries intra-node traffic | §3 |
| `MPI_Init` never returns | UCX transport probing hangs | §5 |
| A tuning gain of a few % does not reproduce | Job-to-job variation is larger than the gain | `references/benchmarking.md` |

## 1. Placement: cores, GPU and network adapter per rank

- **Do not bind a GPU rank to one core.** The GPU runtime's helper threads and the application then
  share a core and waiting for the GPU stalls. Measured on H100: a nearest-neighbour stencil on a
  32³×64 grid took 20.6 ms bound to a core vs 3.07 ms unbound, with bimodal samples (not JIT; warm code).
  - One GPU per node: `mpirun --map-by ppr:1:node --bind-to none`.
  - Several GPUs per node: bind each rank to the NUMA domain of its GPU
    (`--map-by ppr:1:numa --bind-to numa` when there is one GPU per NUMA domain, as on MI300A nodes).
- **Select the device per rank, per node.** Schedulers often expose all allocated GPUs of a node to
  every process. Pick one in a small wrapper started by `mpirun`, from the node-local rank
  (`OMPI_COMM_WORLD_LOCAL_RANK`, `MPI_LOCALRANKID`, `SLURM_LOCALID`), and keep the scheduler's list:
  take entry *i* of the list, not the number *i*.
- **Never forward per-node variables** (`mpirun -x CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`,
  node-local scratch). One PBS system set `CUDA_VISIBLE_DEVICES` to the node's GPU UUID; forwarding it
  made every other node see no GPU. Forward an explicit allow-list instead.
- **Verify, don't assume.** `scripts/rank_topology.sh` prints for every rank: host, allowed CPUs,
  NUMA domain, the GPU(s) it can see with their PCI address and NUMA domain, the HCAs on its NUMA
  domain and `UCX_NET_DEVICES`. For AMD GPUs it ends with `match`/`MISMATCH`.
- **AMD pitfall:** `rocminfo`'s BDF field has no PCI domain. On MI300A nodes all four APUs are
  `02:00.0` in domains 0000–0003, so a BDF comparison gives false results. Match the APU by UUID
  (`rocminfo` "Uuid: GPU-<hex>" = KFD `unique_id` in
  `/sys/class/kfd/kfd/topology/nodes/*/properties`), then read the domain and `location_id` there.
- **Partial-node allocations:** a scheduler that gives you 2 of 4 GPUs may renumber them `0,1` in
  `ROCR_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES` while the ranks run on, say, NUMA 0 and 2. Checked on
  MI300A (PBS, 2, 3 and 4 of 4 APUs): entry *i* of the list was the APU of rank *i*'s NUMA domain.
  cgroups may hide the sysfs entries of GPUs outside the allocation ("not readable" is expected).
- **A request for a few GPUs can span nodes.** On the same PBS system a 3-APU request without a
  placement option was split 1 + 2 over two nodes, so intra-node traffic became inter-node. Ask for
  packing (PBS: `-l place=pack`) when the ranks should share a node, and check the host names.
- **Scheduler start-up hooks can reset variables in every new shell** (seen: PBS writing
  `BASH_ENV`, which re-exports `UCX_NET_DEVICES` whenever bash starts). Set per-rank variables in the
  wrapper, immediately before `exec`-ing the program, not earlier in the job script.

## 2. Which path do GPU buffers take?

- **Ask UCX.** Run once with `UCX_PROTO_INFO=y` and read the table for messages "from cuda/GPU0"
  (or rocm). `rendezvous zero-copy read from remote` = GPUDirect RDMA. `cuda_copy ... frag` = staged
  through host memory. The memory type in the header matters: buffers from a stream-ordered pool
  (`cudaMallocAsync`) showed up as `cuda-managed` and were staged even with `nvidia_peermem`/`gdrdrv`
  loaded (UCX 1.19.1). With plain `cudaMalloc` the same transfer used zero-copy RDMA:
  15 → 19.7 GB/s per direction between 2 H100 nodes; host buffers reached 24.7 GB/s. On GH200 with
  UCX 1.21.0 both allocators reached 24.6 GB/s — measure on your system.
- **Pool memory can also break small messages.** On the same GH200 system, the first 4 KB
  GPU-buffer send from a stream-ordered pool aborted in UCX's `gdr_copy` transport
  (`gdr_pin_buffer failed ... ret:22`, eager protocol); 32 MiB sends were fine. Excluding it
  (`UCX_TLS=^gdr_copy`) or plain `cudaMalloc` fixed every size with unchanged bandwidth. Test the
  smallest message sizes too, with the allocator your application uses.
- **Plumbing check:** `lsmod | grep -E 'nvidia_peermem|gdrdrv'`, `ls /dev/gdrdrv`,
  `ucx_info -d | grep -E 'Transport|Device'` (`cuda_copy`, `cuda_ipc`, `gdr_copy`, `rc_mlx5`, `rocm_*`).
- **Compare the two application transports** at the real message sizes: GPU buffers passed directly
  vs explicit copies to pinned host buffers. Host staging was 1.12–1.28× slower at 2–8 GPUs on the
  H100 system, and 1.10–1.74× slower at 16 devices across the three systems. It can go the other way;
  measure.
- **ROCm IPC on MI300A** (UCX 1.19.0 + an application memory pool): intra-node GPU-direct transfers
  over `rocm_ipc` failed ("Failed to create ipc", then a hang or a GPU memory fault). On the APU, CPU
  and GPU share HBM, so excluding the ROCm transports (`UCX_TLS=^rocm`) made UCX treat GPU buffers as
  host memory: correct and faster than host staging (2 APUs, the same stencil 2.29 vs 3.25 ms).
  This needs GPU memory that the CPU can read: with one older GPU runtime package (AMDGPU.jl 2.9.2)
  the first 4 KB send already segfaulted in UCX's CPU copy, while 2.13.1 worked. Check the allocator
  version before relying on it.
- **Raw numbers without your application:** OSU Micro-Benchmarks (`osu_bw -d cuda D D`,
  `osu_latency`, `osu_allreduce -d rocm`) when the site provides a GPU-aware build. (Not used in our
  campaign; we measured with a 2-rank Isend/Irecv test at halo-face sizes.)

## 3. Network adapters (HCAs) and UCX transports

Nodes with several GPUs often have one HCA per NUMA domain. By default UCX may use any adapter the
scheduler lists in `UCX_NET_DEVICES`.

- **Restricting each rank to the HCA of its own NUMA domain** (`UCX_NET_DEVICES=mlx5_<k>:1` set in the
  wrapper, only from the scheduler's list) raised the node total for 4 ranks/node between 2 MI300A
  nodes from 84 to 197 GB/s (large buffers, simultaneous bidirectional, per direction).
- **But it interacts with intra-node transports.** With one HCA per rank, UCX split large intra-node
  rendezvous between that HCA and `cma` (`process_vm_readv`). Excluding `cma` (`UCX_TLS=^rocm,cma`)
  moved that traffic onto the rank's own HCA (RDMA loopback). For a full stencil application on 8
  APUs (2 nodes, geometric mean over 84 measured rows of several stencils and sizes, UCX 1.19.0):

  | Change from the default | host-staged | GPU-direct |
  |---|---|---|
  | per-rank HCA only | 0.95× (slower) | — |
  | exclude `cma` only | 1.00× | 1.02× |
  | both | 1.33× | 1.47× |

  Measure each change alone and both together; a single change can hide the effect of the other.
  `cma` also cannot read GPU memory ("Bad address" abort) when GPU buffers go through it.
- **Policy:** the scheduler's adapter list is the site's default. Narrowing it per rank is a local
  choice — ask the centre before using it in production, and never use an adapter outside the list.

## 4. Collectives with GPU buffers

Point-to-point and collectives take different code paths. A collective component may stage, reduce
or copy on the CPU, which can fail on GPU memory even when point-to-point works.

- **Seen on two clusters in December 2026 (2 nodes, GPU buffers, `MPI_Allreduce`):**
  - Open MPI 5.0.10 / UCX 1.19.0 on MI300A: the `han` component crashed with SIGBUS in UCX receive
    progress, at 4 KB already, with or without per-rank HCAs. `Sendrecv` up to 32 MiB was fine.
    `OMPI_MCA_coll=^han` fixed every size; `OMPI_MCA_accelerator=null` did not.
  - HPC-X 2.25.1 (Open MPI 4.1.9a1) on GH200: HCOLL segfaulted in `hmca_bcol_ucx_p2p` reduce-scatter
    (32 MiB). `OMPI_MCA_coll_hcoll_enable=0` fixed it.
  - 1-node runs passed in both cases.
- **Broadcast can fail where all-reduce passes.** Same MI300A system, 2 APUs in one node, ROCm
  transports and `cma` excluded: GPU-buffer `Sendrecv` and `Allreduce` passed, `MPI_Bcast` died
  with a bus error in UCX's `rndv_rkey_ptr` protocol (xpmem maps the peer's buffer and copies with
  the CPU). Excluding xpmem (`UCX_TLS=^rocm,cma,xpmem`) or `UCX_RNDV_SCHEME=get_zcopy` fixed it, with
  no change in halo-exchange timings (within 0.2%); `UCX_PROTO_ENABLE=n` did not. So test each
  collective your code uses, not only `Allreduce`.
- **Also on one node:** Open MPI 5.0.8 + UCX 1.19.0, 2× A100 workstation, buffers from CUDA's
  stream-ordered pool (`cudaMallocAsync`): `MPI_Allreduce` aborted with `CUDA: Error in cuMemcpy` in
  coll/cuda; with coll/cuda excluded the CPU reduction segfaulted. Buffers from plain `cuMemAlloc`
  passed every size; point-to-point passed with both. Open MPI 5.0.10 + UCX 1.19.1 on 2 H100
  nodes passed with pool memory. So also vary the allocator.
- **Procedure:** run `Sendrecv` ring, then `Allreduce` and `Bcast`, with GPU buffers at 4 KB, 32 KB,
  512 KB and 32 MiB on 2 nodes (`julia-mpi-gpu` ships `gpu_mpi_diag.jl`; the same loop is easy in
  C). If only collectives fail, list components with `ompi_info | grep "MCA coll"` and disable one
  at a time (`OMPI_MCA_coll=^han`, `OMPI_MCA_coll_hcoll_enable=0`, `OMPI_MCA_coll=^ucc`).
  `OMPI_MCA_*` set in the environment of `mpirun` reaches every rank.
- Collectives on host scalars are not affected; a code that exchanges halos point-to-point and
  reduces on the host never hits this.

## 5. `MPI_Init` hangs

Seen with HPC-X 2.50 (Open MPI 5.0.10rc2, UCX 1.21.0) and with HPC-X 2.25.1/UCX 1.20.0 modules on an
H100 system: `MPI_Init` blocked in UCX's TCP reachability check (netlink `recv` in
`ucs_netlink_init_routing_table_cache`), even with 2 ranks on one node. `UCX_TLS=^tcp` or
`UCX_NET_DEVICES=mlx5_0:1` started in seconds with unchanged bandwidth. The same HPC-X family worked
on another system.

- Native stack of the stuck rank: `gdb -p <pid> -batch -ex 'thread apply all bt'`.
- Restrict transports, then compare with another MPI module of the site.
- Wrap every diagnostic launch in `timeout --signal=TERM --kill-after=15 <sec>`.
- Crashed ranks may leave large core files (about 1.2 GB per rank for a Julia process); set
  `ulimit -c 0` in diagnostic jobs or delete them afterwards.

## 6. Measuring and reporting

Read `references/benchmarking.md` before scaling runs. Short version:

- Separate compute from communication: run once without refreshing halos (wrong result, same kernel
  work). On 8 H100 nodes compute alone scaled 8×, while 71–79% of the real run was halo exchange.
- Try several process grids per device count; report the best and say which.
- Repeat jobs, not only samples. Within a job the spread was 2–5% (90th percentile); between jobs it
  reached 14% for 0.5–2 ms operations on one system and showed a systematic 19–22% shift on another.
- Check correctness with values that must not depend on the decomposition (norms, inner products of
  seeded fields), not only with identities that a consistently wrong exchange also satisfies.

## Bundled files

- `scripts/rank_topology.sh` — run as `mpirun <your options> bash rank_topology.sh`: per-rank host,
  CPUs, NUMA, visible GPUs (PCI address, NUMA), local HCAs, `UCX_NET_DEVICES`; AMD match check by
  UUID. Optional `SELECT_BY_LOCAL_RANK=1` keeps entry *local rank* of the scheduler's GPU list first.
  Ran on MI300A nodes (2–4 APUs, with and without the selection; 2026-12) and on 2 nodes with one H100
  or one GH200 each. On NVIDIA it only reports (nvidia-smi does not apply `CUDA_VISIBLE_DEVICES`).
- `references/benchmarking.md` — planning, recording, variance and error bars, reporting.
