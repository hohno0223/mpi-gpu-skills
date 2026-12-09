# Benchmarking a multi-GPU halo-exchange code

How to plan, run, check and report scaling studies of stencil codes (finite differences, lattice
field theory, ...). The example numbers come from one code on three clusters in 2026: seven
memory-bound 4-D and 5-D stencil operators (from lattice QCD), from a light nearest-neighbour
stencil to heavy ones with about 14× its time per application, on 1× H100 PCIe per node, 1× GH200
per node and 4× MI300A APUs per node, InfiniBand NDR, Open MPI 5.0.10 or HPC-X 2.25.1. Each operator
was timed for three operations (applying it, its adjoint, and both in turn), so one device count
gives 21 rows.

## Contents
1. Plan the runs
2. What to record
3. Correctness that a decomposition bug cannot fake
4. Separate compute from communication
5. Transports and process grids
6. Variance: within a job and between jobs
7. Error bars
8. Tuning order
9. Reporting

## 1. Plan the runs

- **Phases in order.** Smoke test (1 node, tiny grid, correctness), then 2 nodes (inter-node
  exchange), then baselines (1 CPU rank, 1 GPU), then strong and weak scaling at 1–4 nodes, then
  8–16 nodes. Stop at the first phase that fails or looks odd.
- **Strong scaling:** fixed global volume that fits on one device, so the 1-device baseline exists.
  **Weak scaling:** fixed local volume per device; global = local × process grid.
- **Process grids:** run several per device count (1×1×1×4, 2×1×1×2, 2×2×1×1, ...).
- **Budget:** usually nodes × requested time. Time the first 1–2-node jobs and extrapolate. Watch for
  per-result overheads outside the timed region (we lost 30–45 s per result row on 16 nodes to
  package-metadata lookups on a shared filesystem).
- **Re-runs:** never append to a failed job's results; re-run under a new campaign name.

## 2. What to record

One CSV row per measurement: operator, operation, precision, global and local grid, process
grid, transport, launch settings, median/min/max time per call, verification result and the raw
verification values (§3). Next to the CSV: software versions, environment/lock files, node names,
module list, job log and a `COMPLETED` marker written last. Refuse to append rows whose header
differs from the file's header. Hash the inputs of every analysis so a report can name its files.

## 3. Correctness that a decomposition bug cannot fake

For a linear operator A, identities such as ⟨φ, Aψ⟩ = ⟨A†φ, ψ⟩ or ⟨ψ, A†Aψ⟩ = ‖Aψ‖² also hold
for a wrong but self-consistent operator, e.g. one whose halo exchange is skipped in both A and A†.

- Generate fields from a seed in a way that does not depend on the process grid.
- Record the raw values (‖Aψ‖², ⟨φ, Aψ⟩) and compare them between process grids and transports.
  They must agree to rounding. In our runs 5 grids on CPU (1–16 ranks) and 4 GPU combinations
  (2 grids × 2 transports, 8 APUs on 2 nodes) agreed within 10⁻¹⁵ relative for all 7 operators.
- When the halo is ≥1/4 of the local grid in the split direction, a missing or wrong exchange
  changes these values by orders of magnitude more than rounding.

## 4. Separate compute from communication

Add a mode that does not refresh halos ("clean": filled once, never exchanged). The result is wrong
but the kernel work is the same. Compare with the real ("dirty") run at each device count.

- **Compute scales, the real run does not** → communication is the limit. Example, 8 H100 nodes:
  compute alone 8.0× (light stencil) and 10.2× (heavy stencil) faster than 1 GPU; the real run 1.7–3.2×;
  71–79% of the time was halo exchange. Levers: overlap with interior compute, fewer/larger
  messages, fewer split directions. Kernel tuning will not help.
- The dirty − clean difference also contains packing, unpacking and synchronisation, not only MPI.
- If clean and dirty run in separate jobs, the job-to-job variation (§6) enters their difference.
- Superlinear compute speedup can appear when the local data starts to fit in cache.

## 5. Transports and process grids

- **Transports and raw bandwidth:** time both application transports (GPU buffers passed directly,
  copies to pinned host buffers) and the raw MPI bandwidth at your face sizes (2 ranks,
  2×Isend/2×Irecv like a halo). Measured numbers are in SKILL.md §2.
- **Process grids:** fewer split directions often win. In weak scaling 4×4×1×1 on 16 GPUs beat
  2×2×1×2 on 8 GPUs. The worst grid at one device count was typically 1.1–1.15× slower than the
  best, up to 1.85× in weak scaling.

## 6. Variance: within a job and between jobs

- **Within a job.** Take ≥5 samples of several applications each, report the median. The spread
  (median − minimum) had a 90th percentile of 2–5% even for operations under 2 ms. max/min is not a
  useful spread measure: single samples were sometimes >10× slower.
- **Between jobs.** Repeat identical configurations in separate jobs (other nodes) and compute
  |t₂/t₁ − 1| per row, then its 90th percentile per range of operation time (e.g. 0.5–2 ms,
  2–10 ms, ≥10 ms). It is a property of the system and its load, not of the hardware type: on
  three clusters we saw 0.2–14% on one, 0.4–1.8% on another and 10–28% on a third, and on the first
  the shortest operations varied most.

- **Random or systematic?** If nearly all rows of the repeat move in the same direction, it is a
  shift (node placement, queue, firmware), not noise. On one cluster the repeat was faster for
  every operator (19–22% for the three heaviest, 3–8% for the others), so its large percentiles
  described a shift between two jobs, not a spread around one value. Report such a shift
  separately and do not average it away.
- A gain smaller than the between-job percentile needs repeated jobs before you claim it.

## 7. Error bars

- A time from a multi-device run: the between-job 90th percentile for its system and time range.
  Bins with fewer than ~10 repeat pairs: use the larger of that bin and the next.
- A single-device time: the largest difference seen between identical settings in separate jobs
  (we saw ≤2.6%).
- Ratios of two times from separate jobs (speedup T₁/Tₙ, time retention, 1 − clean/dirty): add the
  relative errors in quadrature.
- A geometric mean of many row ratios measured in one job (e.g. host-staged/direct over the 21
  operator × operation rows):
  the 90% range of the mean, ±1.645 standard errors of the log ratios.
- Say in the caption which of these each bar is, and where a repeat existed only for some device
  counts.

## 8. Tuning order (largest effect first, in our experience)

1. Process binding for GPU ranks (no single-core binding): 4–7×.
2. Network adapter and transport selection on multi-HCA nodes: 1.33–1.47× on MI300A, only with both
   changes (see SKILL.md §3).
3. Direct GPU transport vs host staging: up to 1.28× (H100) and 1.74× (MI300A).
4. Process grid: 1.1–1.85×.
5. GPU kernel launch settings (vendor-specific): a smaller workgroup on MI300A gave up to 2.7×
   because the default spilled registers to scratch. How much this helps depends on how your
   kernels are generated (compiler, portability layer); check register and scratch use first.
6. Allocator (GPUDirect RDMA): 1–5% end to end on H100, up to 24% on the shortest operator.
7. UCX fragment sizes and similar: mixed; a 2-node gain reversed at 8 nodes.

## 9. Reporting

- Strong scaling: speedup T₁/Tₙ against the ideal line. Weak scaling: T₁/Tₙ (ideal 1). Log₂ axes
  for device counts. Add the error bars of §7.
- Separate like-for-like comparisons (same grid, precision, launch policy) from each system's
  tuned best. Say what "1 device" and "1 node" mean on each system.
- Single-device efficiency: stencils are memory-bound. Report bandwidth against measured STREAM
  triad and nominal HBM, and say which byte model. Analytic byte bounds can be uninformative (a
  stencil with 3-hop terms on H100: 1.1–2.7 TB/s depending on the model); measure DRAM traffic with
  Nsight Compute (`dram__bytes_read.sum`, `dram__bytes_write.sum`) or rocprof.
- Keep one colour per system across all figures, distinguish variants by marker, never by a new
  colour.
