# Skills for MPI, GPUs and Julia

[日本語](README_ja.md)

These AI-agent skills collect what we learned, and the tools we wrote, while running, measuring and
tuning GPU MPI programs on multi-node clusters. They come from a benchmark of lattice-QCD Dirac
operators (stencil computations written in Julia) on three kinds of GPU systems in December 2026:

- 1× H100 PCIe per node (Open MPI 5.0.10, UCX 1.19.1)
- 1× GH200 per node (HPC-X 2.25.1 = Open MPI 4.1.9a1, UCX 1.21.0)
- 4× MI300A APUs per node (Open MPI 5.0.10, UCX 1.19.0)

All of them were connected by InfiniBand NDR. The skills do not depend on a particular centre or
machine. For queues, modules, resource requests and budgets, follow your centre's documentation.

## The skills

| Skill | Scope | Typical questions |
| --- | --- | --- |
| [`mpi-gpu-hpc`](skills/mpi-gpu-hpc/SKILL.md) | MPI + GPU in any language | It got slow on 2 nodes. Only collectives crash with GPU buffers. Pinning the HCA made it slower. Is GPUDirect RDMA really used? `MPI_Init` never returns. How should I plan scaling runs? |
| [`julia-mpi-gpu`](skills/julia-mpi-gpu/SKILL.md) | Julia (MPI.jl, CUDA.jl, AMDGPU.jl) | The job does not start. It dies with `Caught signal 11`. Passing GPU arrays to MPI crashes or hangs. Ranks use the wrong GPU. Jobs run a different Julia. JACC.jl kernels are slow on one GPU. |

`julia-mpi-gpu` refers to `mpi-gpu-hpc` for the language-neutral parts, so install the two together.
`mpi-gpu-hpc` also works on its own.

Each skill starts with a table from symptoms to sections and a short "first, in this order" list.
Every finding names the software versions it was seen with. Many results change with the MPI and
UCX versions, so treat them as "check this first" and confirm them on your own system.

## Installing

Each skill is one folder: a `SKILL.md` (name and description at the top) plus bundled scripts and
reference notes. For each agent, install one way only (plugin or copied folders): with both, the
agent lists every skill twice (once as `mpi-gpu:<name>`).

- **Claude Code, as a plugin:** this repository is also a Claude Code marketplace. In Claude Code,
  run the following to install both skills:

  ```
  /plugin marketplace add hohno0223/mpi-gpu-skills
  /plugin install mpi-gpu@hohno0223-skills
  ```

  With Claude Code 2.1.275 or later, `/plugin install mpi-gpu --marketplace hohno0223/mpi-gpu-skills`
  does it in one line. Update from `/plugin` (auto-update is off by default for third-party
  marketplaces). Installed as a plugin, the skills are named `mpi-gpu:mpi-gpu-hpc` and
  `mpi-gpu:julia-mpi-gpu`.
- **Claude Code, by copying folders:** copy the skill folders to `~/.claude/skills/` (for you) or to
  `.claude/skills/` in a repository (for that project).

  ```bash
  git clone https://github.com/hohno0223/mpi-gpu-skills.git
  mkdir -p ~/.claude/skills
  cp -r mpi-gpu-skills/skills/mpi-gpu-hpc mpi-gpu-skills/skills/julia-mpi-gpu ~/.claude/skills/
  ```

  The agent reads a skill when a question matches its description. You can also ask for one by
  name, e.g. "use the mpi-gpu-hpc skill to find out why 2 nodes are slow".
- **Codex:** the same repository works as a Codex plugin marketplace (checked with Codex CLI
  0.146). In a terminal, run:

  ```bash
  codex plugin marketplace add hohno0223/mpi-gpu-skills
  codex plugin add mpi-gpu@hohno0223-skills
  ```

  To update, run `codex plugin marketplace upgrade` and then the `codex plugin add` line again.
  The skills are again named
  `mpi-gpu:mpi-gpu-hpc` and `mpi-gpu:julia-mpi-gpu`. To copy folders instead, put them in
  `~/.agents/skills/`.
- **Antigravity:** the Antigravity CLI imports this repository as a Claude Code plugin from a local
  clone (checked with `agy` 1.1.15):

  ```bash
  git clone https://github.com/hohno0223/mpi-gpu-skills.git
  agy plugin install mpi-gpu-skills
  ```

  To update, run `git pull` in the clone and the install line again. To copy folders instead, put
  them in `~/.agents/skills/`.
- **Other agents that read the same skill format ([Agent Skills](https://agentskills.io)):** put
  each folder under `skills/` in that agent's skills directory. On claude.ai and Claude Desktop,
  upload a skill folder as a ZIP.
- **Without an agent:** `SKILL.md` is plain Markdown, and the scripts run on their own.

## Bundled scripts

Run the Julia scripts with an environment (`--project=<env>`) whose MPIPreferences point to the
system MPI.

| Script | What it does |
| --- | --- |
| `skills/mpi-gpu-hpc/scripts/rank_topology.sh` | Prints each rank's host, CPUs, NUMA domain, visible GPUs, nearby HCAs and `UCX_NET_DEVICES`. On AMD it matches APUs by UUID. Needs no MPI library. |
| `skills/julia-mpi-gpu/scripts/gpu_mpi_diag.jl` | Tries a host-buffer reduction, GPU-buffer point-to-point, `Allreduce!` and `Bcast!` from 4 KiB to 32 MiB, and shows the first path that breaks. |
| `skills/julia-mpi-gpu/scripts/rank_wrapper.sh` | Sits between `mpirun` and `julia`; sets the GPU, HCA, depot and core-dump settings per rank, then `exec`s. |
| `skills/julia-mpi-gpu/scripts/mpi_bw.jl` | Measures bidirectional bandwidth between 2 ranks the way a halo exchange does it (2 Isend + 2 Irecv), for GPU and host buffers. |
| `skills/julia-mpi-gpu/scripts/gdr_check.sh` | Checks the GPUDirect components and compares `mpi_bw.jl` with and without CUDA.jl's memory pool, with a verdict. |
| `skills/julia-mpi-gpu/scripts/gc_signal_test.jl` | Tests whether UCX kills ranks on the signals of Julia's garbage collector. |
| `skills/julia-mpi-gpu/scripts/drop_ld_entries.sh` | Removes clashing `LD_LIBRARY_PATH` entries added by site modules, by regular expression. |
| `skills/julia-mpi-gpu/scripts/jacc_launch_override.jl` | Runs a JACC.jl program with another register cap or block/workgroup size, without editing packages or the application (variables `JACC_MAXREGS`, `JACC_THREADS`, `JACC_MAXTHREADS`). |

Examples:

```bash
# Check rank placement (with the same mpirun options as the application)
mpirun -np 8 --map-by ppr:1:numa --bind-to numa bash skills/mpi-gpu-hpc/scripts/rank_topology.sh

# Diagnose GPU-buffer MPI (1 node, then 2 nodes; use timeout, since broken paths can hang)
timeout 600 mpirun -np 2 --map-by ppr:1:node --bind-to none \
    bash skills/julia-mpi-gpu/scripts/rank_wrapper.sh \
    julia --project=<env> skills/julia-mpi-gpu/scripts/gpu_mpi_diag.jl cuda
```

The comment at the top of each script explains its arguments and environment variables.

## Tested with

- Julia 1.13, MPI.jl 0.20, MPIPreferences 0.1
- CUDA.jl 6.5–6.6, AMDGPU.jl 2.9–2.13
- JACC.jl 1.4–1.5 (GPU kernels of the measured application)
- Open MPI 5.0, HPC-X 2.25.1 (Open MPI 4.1.9a1), UCX 1.19–1.21; MPICH for local checks

Which script ran on which hardware and versions is listed under "Bundled files" at the end of each
`SKILL.md`.

## Caveats

- Everything was measured in December 2026. Symptoms and gains can change with new versions; check
  on your system before relying on them.
- Times and speedups are examples for those systems and their load. Between jobs, the same setting
  differed by under 2% to 28% (90th percentile), depending on the system; repeat in separate jobs
  before comparing small differences.
- Settings that differ from your centre's defaults, such as narrowing the network adapters per
  rank, should be checked with the centre before production use.
- The scripts are meant to run on shared systems. Follow your centre's rules and try them first with
  few resources and a short time limit.
- This is personal work. It is not provided or endorsed by the centres named in the
  acknowledgements, by the developers of the software it covers, or by Anthropic. The content and
  scripts come with no warranty ([LICENSE](LICENSE)).
- Please report errors and suggestions through GitHub Issues.

## Related resources

- MPI.jl: https://github.com/JuliaParallel/MPI.jl
- CUDA.jl: https://github.com/JuliaGPU/CUDA.jl
- AMDGPU.jl: https://github.com/JuliaGPU/AMDGPU.jl
- JACC.jl: https://github.com/JuliaORNL/JACC.jl
- UCX: https://github.com/openucx/ucx

## Acknowledgements

This work used computational resources of Pegasus, Sirius and Miyabi (JCAHPC) provided by
Multidisciplinary Cooperative Research Program in Center for Computational Sciences, University of
Tsukuba. The text and scripts were prepared with the help of Claude Opus 5.5 (Anthropic). The
measurements were taken by the author on real systems, and the text was checked against the
measurement logs. The author reviewed and edited the content as needed and takes full
responsibility for it.

## License

MIT License ([LICENSE](LICENSE)). Each skill folder carries the same LICENSE. Parts of
`skills/julia-mpi-gpu/scripts/jacc_launch_override.jl` are adapted from JACC.jl (MIT License,
Copyright (c) 2023 UT-BATTELLE, LLC); its notice is kept at the top of that script.
