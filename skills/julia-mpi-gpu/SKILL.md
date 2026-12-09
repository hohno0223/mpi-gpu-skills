---
name: julia-mpi-gpu
license: MIT (see LICENSE)
description: Field-tested guidance for running Julia with MPI.jl and CUDA.jl or AMDGPU.jl on multi-node GPU clusters - MPIPreferences and the system MPI, shared depots and juliaup in batch jobs, package load order, shared-library clashes from site modules, UCX killing ranks on Julia's GC signals, the CUDA.jl memory pool and GPUDirect RDMA, per-rank device selection under batch systems, core dumps, qsub quirks, and JACC.jl kernel launch settings. Bundles a GPU-buffer MPI diagnostic, a per-rank wrapper, a halo-like bandwidth test, a GC-signal test and a JACC launch-settings override. Use whenever a Julia MPI job does not start, dies with "Caught signal 11" or segfaults, hangs or crashes when GPU arrays are passed to MPI, picks the wrong GPU, runs a different Julia than expected, or is slower than expected (also slow JACC kernels on one GPU) - even if UCX or MPI is not mentioned. Language-neutral MPI/GPU diagnosis (rank placement, transports, HCAs, collectives, benchmarking) is in the skill mpi-gpu-hpc.
---

# Julia + MPI.jl + GPU on clusters

From bringing a Julia stencil code (MPI.jl, CUDA.jl/AMDGPU.jl, JACC.jl) up on three systems in
2026: 1× H100 PCIe per node (Open MPI 5.0.10, UCX 1.19.1), 1× GH200 per node (HPC-X 2.25.1) and
4× MI300A APUs per node (Open MPI 5.0.10 with ROCm). Each item says what was seen on which software;
re-check version-dependent ones on your stack. Language-neutral diagnosis is in the skill
`mpi-gpu-hpc`. Nothing here depends on a particular cluster; follow your centre's documentation
for queues, modules and resource requests.

## First, in this order

1. Record the stack: Julia, MPI.jl, CUDA.jl/AMDGPU.jl, `MPI.Get_library_version()`, `ucx_info -v`,
   driver/ROCm. Most items below depend on it.
2. Check that MPI.jl loads the MPI that `mpirun` belongs to (§1) and that every rank finds the same
   depot and Julia (§2).
3. Run `scripts/gpu_mpi_diag.jl` on 1 node and on 2 nodes, inside `timeout`, through
   `scripts/rank_wrapper.sh` when a node has several GPUs. It stops at the first broken path:
   host-buffer MPI, GPU point-to-point, or GPU collectives.
4. Only then run the application.

## Triage

| Symptom | Section |
|---|---|
| `Caught signal 11 (Segmentation fault: invalid permissions for mapped object)`, backtrace in GC | 4 |
| UCX warns `unused environment variable: UCX_MEMTYPE_CACHE` | 4 |
| Segfault inside MPI when a GPU array is passed (`MPIR_Typerep_pack`, `opal_convertor_pack`) | 5 |
| GPU point-to-point works, `MPI.Allreduce!` or `MPI.Bcast!` on GPU arrays crashes | 5, then `mpi-gpu-hpc` §4 |
| First GPU-array send segfaults in UCX's CPU copy on an APU | 5 |
| Small CuArray send aborts: `gdr_pin_buffer failed`, `failed to register buffer with mem type domain cuda` | 5, 6 |
| GPU↔GPU bandwidth well below the link | 6 |
| All ranks use one GPU, or ranks on the 2nd node see no GPU | 7 |
| MPIPreferences cannot find `libmpi`, or `MPI.has_cuda()` is false | 1 |
| Wrong Julia version or packages in jobs; `julia` hangs at start | 2 |
| "could not find an appropriate CUDA runtime"; zstd/cuBLAS symbol errors | 3 |
| Variables set in the job script are gone in the ranks; comma-separated values are cut | 7, 8 |
| Quota full after crashes | 8 |
| JACC kernels slow on one GPU, especially AMD; spills to scratch | 9 |

## 1. MPIPreferences and the system MPI

Use the site MPI so UCX, InfiniBand and the GPU-aware paths are available:

```julia
using MPIPreferences
MPIPreferences.use_system_binary(; library_names=["/path/to/libmpi.so"], mpiexec="mpirun")
```

- Pass `library_names` when the MPI module sets `PATH` but not `LD_LIBRARY_PATH` (seen with an
  NVIDIA HPC-X module).
- Check from a fresh process that `MPI.Get_library_version()` matches `mpirun --version`. Redo the
  setup, and start a new measurement campaign, whenever the MPI module changes.
- `MPI.has_cuda()` / `MPI.has_rocm()` only report what the library advertises. With HPC-X 2.25.1
  `MPI.has_cuda()` was false, yet CuArrays passed to MPI worked. Test with `gpu_mpi_diag.jl`.
- MPI.jl's default MPICH_jll is not GPU-aware: passing a CuArray segfaults in `MPIR_Typerep_pack`
  (reproduced on a workstation, 2026-12).

## 2. Depot, Julia binary and shell start-up

- Put the depot on a filesystem every compute node reads. Export `JULIA_DEPOT_PATH` and the Julia
  path in the job script and forward them (`mpirun -x`).
- `~/.bashrc` often returns early in non-interactive shells, so juliaup/depot settings vanish in
  batch jobs and ssh commands and another Julia runs. Login scripts can also overwrite
  `JULIA_DEPOT_PATH`: pass the depot under another name (e.g. `JOB_JULIA_DEPOT`) and set
  `JULIA_DEPOT_PATH` from it in the rank wrapper.
- The juliaup launcher can start a background self-update that hangs and locks its config. In jobs
  call the real binary (`<depot>/juliaup/julia-<ver>/bin/julia`).
- Precompile in a job or once on a login node of the same architecture before large jobs; many
  ranks precompiling at once on a shared filesystem is slow.
- Do not call `Pkg` functions in the run loop: with all ranks of several nodes calling
  `Pkg.dependencies()` it took ~3 s per extra node and call site (up to 10 s with 96 ranks,
  Lustre); a benchmark that did it per CSV row lost 30–45 s per row on 16 nodes. Look versions up
  once at start-up.
- `timeout` can leave precompile child processes behind; check for them.

## 3. GPU packages: runtime, load order, library clashes

- **CUDA.jl on login nodes without a driver** cannot choose a runtime. Run the first
  `using CUDA; CUDA.versioninfo()` in a job, or pin it with `CUDA.set_runtime_version!(v"<ver>")`
  (a version the driver supports; `nvidia-smi` shows the maximum).
- **AMDGPU.jl with a system ROCm:** run `AMDGPU.set_rocm_version!(; local_rocm=true)` once, so it
  uses the ROCm that the MPI and UCX were built against instead of its bundled copy.
- **Load the GPU package before MPI.** With HPC-X, UCX's CUDA module needs the CUDA runtime; if
  CUDA.jl loads it first, UCX initialises even after the module's CUDA paths are removed. On ROCm,
  initialise the GPU backend (e.g. `JACC.@init_backend`) before `import MPI`.
- **`LD_LIBRARY_PATH` from site modules** outranks Julia's RUNPATH. SDK modules prepend `/lib64`,
  `compilers/lib`, `cuda/<ver>/lib64`, `math_libs`, ... Seen: a segfault while precompiling (system
  zstd 1.5.1 instead of 1.5.7), cuBLAS failing with a foreign libcublasLt. After `module load`, drop
  the entries MPI/UCX does not need:
  `source scripts/drop_ld_entries.sh; LD_LIBRARY_PATH=$(drop_ld_entries "$LD_LIBRARY_PATH" '<regex>')`,
  then check `ldd` of `libmpi.so` and `using CUDA` in a job. Re-check after module updates.

## 4. UCX and Julia's GC signals

Julia's GC raises SIGSEGV on purpose at safepoints. UCX's default `UCX_ERROR_SIGNALS` includes
SEGV, so UCX treats the fault as a crash and kills the rank.

- Set `UCX_ERROR_SIGNALS=ILL,BUS,FPE` in the job environment and forward it (`mpirun -x`).
- MPI.jl sets this variable and `UCX_MEMTYPE_CACHE=no` itself in `__init__`, but too late: with a
  system MPI, MPIPreferences' own `__init__` has already `dlopen`ed libmpi, which loads libucs and
  reads the UCX configuration. So both settings are ignored and UCX warns
  `unused environment variables: UCX_MEMTYPE_CACHE; UCX_ERROR_SIGNALS` (UCX 1.19 still has both
  variables: `ucx_info -c`). Checked 2026-12 (MPI.jl 0.20.29, MPIPreferences 0.1.12, Open MPI 5.0.8,
  UCX 1.19.0): libucs was loaded right after `import MPIPreferences`; `gc_signal_test.jl` with
  2 ranks died with `Caught signal 11` when the variable was only set by MPI.jl and finished when
  it came from the job environment (`mpirun -x`).
- Also reproduced on 2 nodes (Open MPI 5.0.10, UCX 1.19.1). On 2 GH200 nodes (HPC-X 2.25.1,
  UCX 1.21.0) one run without the variable passed, although `ucx_info -c` still showed the default
  `UCX_ERROR_SIGNALS=ILL,SEGV,BUS,FPE`: a pass does not rule the crash out, so keep the setting. Run
  `scripts/gc_signal_test.jl` (`--threads=4`) on a new system without and with the variable.
- `UCX_MEMTYPE_CACHE=n` brought no benefit on H100 (GPU-buffer bandwidth 15 → 12–14 GB/s). It is a
  workaround for UCX misdetecting the memory type of GPU buffers; use it only if you see that.

## 5. GPU arrays in MPI calls

Run `scripts/gpu_mpi_diag.jl` (1 node, then 2 nodes; 4 KiB to 32 MiB so both eager and rendezvous
protocols are hit). Reading the result:

- **Stage 2 (point-to-point) fails:** the MPI is not GPU-aware, or a GPU transport is broken. On
  MI300A, ROCm IPC failed or hung with GPU buffers and cma cannot read GPU memory:
  `UCX_TLS=^rocm,cma,xpmem` fixed it (see `mpi-gpu-hpc` §2; xpmem for `Bcast!`, below). This relies
  on the CPU reading GPU memory: AMDGPU.jl 2.13.1 worked, 2.9.2 segfaulted at the first 4 KB send
  (also with `HSA_XNACK=1`). JACC 1.5.1 restricts AMDGPU.jl to ≤ 2.9, so with it use host-staged
  transfers (checked 2026-12, Open MPI 5.0.10, UCX 1.19.0). Set comma-containing values inside the job
  script, not via `qsub -v` (§8).
- **Stage 2 aborts at the smallest size only, with CUDA.jl's pool:** on 2 GH200 nodes (HPC-X 2.25.1,
  UCX 1.21.0, CUDA.jl 6.5) the first 4 KiB `Sendrecv!` aborted both ranks with `gdr_pin_buffer
  failed ... ret:22` in UCX's eager path: the gdr_copy transport could not pin pool memory.
  `UCX_TLS=^gdr_copy` or `JULIA_CUDA_MEMORY_POOL=none` made every stage pass; bandwidth was the same
  without gdr_copy (24.6 GB/s). 32 MiB messages and a small stencil halo exchange passed with the pool,
  so a test with only large buffers misses it.
- **Stage 3 (collectives) fails while stage 2 passes:** a collective component mishandles GPU
  memory. Seen four times:
  - Open MPI 5.0.10 on MI300A: HAN, bus error even at 4 KB → `OMPI_MCA_coll=^han`.
  - Same system, one node: `Allreduce!` passed but `Bcast!` hit a bus error in UCX's xpmem path
    (`rndv_rkey_ptr`) → also exclude xpmem. Test every collective you use.
  - HPC-X 2.25.1 on GH200: HCOLL segfault at 32 MiB across 2 nodes → `OMPI_MCA_coll_hcoll_enable=0`.
  - Open MPI 5.0.8 + UCX 1.19.0 with CUDA.jl 6.6 on a 2-GPU workstation: `Allreduce!` aborted with
    `CUDA: Error in cuMemcpy` in coll/cuda; excluding coll/cuda gave a segfault in the CPU reduction.
    With `JULIA_CUDA_MEMORY_POOL=none` all stages passed. Point-to-point worked either way.
    (Open MPI 5.0.10 + UCX 1.19.1 on 2 H100 nodes passed with the pool on.)
  Follow `mpi-gpu-hpc` §4 to find the component.
- Open MPI's ob1 shared-memory path aborted (`Error in accelerator memcpy`) where the UCX path
  worked on the same workstation: prefer `--mca pml ucx` with GPU buffers.

## 6. CUDA.jl's memory pool and GPUDirect RDMA

CUDA.jl allocates from the stream-ordered pool (`cudaMallocAsync`) by default. UCX treats those
buffers as *cuda-managed* and pipelines them through host memory even with `nvidia_peermem` loaded.
With `JULIA_CUDA_MEMORY_POOL=none` (plain `cuMemAlloc`) UCX uses zero-copy GPUDirect RDMA.

- Measured, 2 nodes, NDR200, UCX 1.19.1, CUDA.jl 6.5: 15 → 19.7 GB/s per direction (host buffers
  24.7). Application gain only 1–5% (24% on the shortest operator): the halo exchange was
  latency-bound. On GH200 with HPC-X 2.25.1 pool buffers already reached 24.6 GB/s.
- Verify with `UCX_PROTO_INFO=y`: `from cuda/GPU0 ... rendezvous zero-copy` is GPUDirect;
  `from cuda-managed/GPU0 ... cuda_copy ... frag` goes through host memory.
  `scripts/gdr_check.sh` runs `scripts/mpi_bw.jl` with the pool on and off and prints a verdict.
- Forward `JULIA_CUDA_MEMORY_POOL` with `mpirun -x`. Without the pool, allocations are slower:
  allocate communication buffers once and reuse them.
- With the pool, `UCX_RNDV_SCHEME=put_zcopy` gave 0.55 GB/s instead of 15 GB/s. Avoid it unless
  measured.

## 7. Per-rank devices and settings

- Do not forward device masks or node-local paths (`CUDA_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`,
  `HIP_VISIBLE_DEVICES`, scratch dirs). Some batch systems set `CUDA_VISIBLE_DEVICES` to the node's
  GPU UUID; forwarded, other nodes see no GPU (`CUDA_ERROR_NO_DEVICE`).
- Forward an allow-list (`PATH`, `LD_LIBRARY_PATH`, the depot, `JULIA_NUM_THREADS`, `UCX_*`,
  `JULIA_CUDA_MEMORY_POOL`, `OMPI_MCA_*`).
- With several GPUs per node, pick one per node-local rank from the scheduler's mask in a wrapper
  just before `exec julia`: `scripts/rank_wrapper.sh` (`GPU_BACKEND=cuda|amdgpu`, optional
  `SELECT_LOCAL_HCA=1`, `JOB_JULIA_DEPOT`, core dumps off). Selecting inside Julia also works for
  CUDA (`CUDA.device!(local_rank)`) but the wrapper keeps HCA and device choices together.
- Some batch systems reset variables in **every new bash** via `BASH_ENV` (seen: the network-device
  list on an MI300A system). Settings made in the job script before `mpirun` are then lost in
  ranks started through bash; make them in the wrapper.
- Check the result with `RANK_WRAPPER_VERBOSE=1` and the `rank_topology.sh` script of
  `mpi-gpu-hpc`.

## 8. Batch-job housekeeping

- **Core dumps:** a crashed Julia rank leaves a ~1.2 GB core; one failed diagnostic job left 6
  (7 GB) in the work directory. `rank_wrapper.sh` sets `ulimit -c 0` unless `KEEP_CORE_DUMPS=1`.
- **`qsub -v` splits on commas** (PBS): `-v UCX_TLS=^rocm,cma` passes `^rocm` and a bogus variable
  `cma`. Export comma-containing values inside the job script.
- Wrap diagnostic launches in `timeout --signal=TERM --kill-after=15 <sec>`: broken collectives can
  hang instead of crashing.
- Diagnose hangs with `gdb -p <pid> -batch -ex 'thread apply all bt'` (see `mpi-gpu-hpc` §5).

## 9. JACC kernel launch settings

JACC compiles `parallel_for` kernels with backend defaults. `scripts/jacc_launch_override.jl` runs a
script with other settings without editing JACC or the application (it patches JACC's extension;
re-check after a JACC update):

```bash
JACC_MAXREGS=200 julia --project=<env> scripts/jacc_launch_override.jl <script.jl> [args]  # NVIDIA register cap
JACC_THREADS=128 ...                                                                     # NVIDIA block size
JACC_MAXTHREADS=128 ...                                                                  # AMD workgroup size
```

Measured with JACC 1.4–1.5 on memory-bound stencil kernels (Float64, 2026):

- **MI300A: large gains.** JACC compiles for 1024 work-items per workgroup, which limits registers
  per work-item and causes scratch spills. Compiling and launching with 128 or 256 made the kernels
  1.4–2.7× faster (also with JACC 1.5.1 + AMDGPU.jl 2.9.2). Try 128 and 256; the script applies one
  value to all kernels of a run, so compare kernels in separate runs.
- **H100 / GH200: small gains.** A register cap of 200 or 168, or 128 threads per block, changed
  times by ≤3.5% (within job-to-job noise) except one kernel (7–15%). A tighter cap hurts: cap 128
  raised spills and times by 14–29% (A100, H100, GH200).
- **Look at spills first.** The override prints per-thread spill for CUDA kernels (`local_bytes`);
  on AMD use the kernel trace of `rocprofv3` (scratch size). On MI300A, kernels that spilled gained
  1.9–2.7×, kernels without spills 1.4–1.6×.
- Check that results with a setting still pass the application's own correctness checks.

## Bundled files

All Julia scripts take `--project=<env>` with MPI.jl configured for the system MPI.

- `scripts/gpu_mpi_diag.jl [cuda|amdgpu]`: host-buffer Allreduce, GPU point-to-point ring, GPU
  `Allreduce!`/`Bcast!` at 4 KiB–32 MiB; PASS per stage. Sizes via `GPU_MPI_DIAG_SIZES`. Tested on a
  2× A100 workstation (CUDA.jl 6.6, Open MPI 5.0.8, MPICH_jll) and on 2 MI300A APUs (AMDGPU.jl
  2.13.1 and 2.9.2, Open MPI 5.0.10), where it found the `Bcast!` and AMDGPU.jl 2.9 failures of §5,
  and on 2 H100 nodes (CUDA.jl 6.5.1 pool on, Open MPI 5.0.10, UCX 1.19.1: all stages passed) and
  2 GH200 nodes (HPC-X 2.25.1, where it found the gdr_copy abort of §5).
- `scripts/rank_wrapper.sh`: per-rank device, adapter, depot and core-dump settings, then `exec`.
  Tested locally with Open MPI and MPICH launchers, on 2 MI300A APUs and on 2 nodes with one H100 or
  one GH200 each (device and HCA selection).
  Start Julia from it directly: a `bash -c` after it can reset values a batch system re-applies
  through `BASH_ENV` (seen with `UCX_NET_DEVICES`).
- `scripts/mpi_bw.jl`: 2-rank bidirectional bandwidth, halo-like (2 Isend + 2 Irecv), CUDA and host.
  Ran between 2 H100 nodes and 2 GH200 nodes (the numbers in §6).
- `scripts/gdr_check.sh`: GPUDirect plumbing report and `mpi_bw.jl` with pool on/off, with verdicts.
- `scripts/gc_signal_test.jl`: tests for the GC-signal crash of §4 (2026-12, 2 H100 nodes: signal 11
  without the variable in the job environment, passed with it; 2 GH200 nodes: passed both ways).
- `scripts/drop_ld_entries.sh`: removes entries matching a regex from a path list.
- `scripts/jacc_launch_override.jl <script.jl> [args]`: runs a JACC script with `JACC_MAXREGS`,
  `JACC_THREADS` (CUDA) or `JACC_MAXTHREADS` (AMDGPU) (§9); prints registers and spills once per CUDA
  kernel. CUDA path tested with JACC 1.5.1 on A100, H100 and GH200; AMD path on MI300A with JACC
  1.4.0 and 1.5.1 (AMDGPU.jl 2.13.1 and 2.9.2). Adapts code from JACC.jl (MIT, Copyright (c) 2023
  UT-BATTELLE, LLC); the notice is in the script header.
