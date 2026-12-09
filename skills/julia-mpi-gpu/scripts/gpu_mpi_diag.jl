# Which MPI operations work from Julia with GPU buffers? Runs, in order:
#   1. a GPU reduction on every rank and a host-buffer MPI.Allreduce of the result,
#   2. a point-to-point ring (Sendrecv!) with GPU buffers at growing sizes,
#   3. MPI.Allreduce! and MPI.Bcast! with GPU buffers at growing sizes.
# Each stage prints PASS lines from rank 0; the first failure (wrong data, crash or hang) shows which
# path is broken. Point-to-point passing while collectives crash points at a collective component
# (see the mpi-gpu-hpc skill, "Collectives with GPU buffers").
#
# Usage (wrap in `timeout`, collectives can hang instead of crashing):
#   mpirun -np <n> [launcher options] julia --project=<env with MPI and CUDA or AMDGPU> gpu_mpi_diag.jl [cuda|amdgpu]
# The backend defaults to the environment variable GPU_BACKEND, then to whichever package loads.
# GPU_MPI_DIAG_SIZES overrides the element counts (Float64), e.g. "512,4194304".
# Load the GPU package before MPI: some MPI builds need the GPU runtime that package brings.

backend = isempty(ARGS) ? get(ENV, "GPU_BACKEND", "") : ARGS[1]
if isempty(backend)
    backend = Base.find_package("CUDA") !== nothing ? "cuda" :
              Base.find_package("AMDGPU") !== nothing ? "amdgpu" : error("neither CUDA nor AMDGPU is in the project")
end
if backend == "cuda"
    using CUDA
    const GPUArray = CuArray
    gpu_sync() = CUDA.synchronize()
    gpu_name() = CUDA.name(CUDA.device())
elseif backend == "amdgpu"
    using AMDGPU
    const GPUArray = ROCArray
    gpu_sync() = AMDGPU.synchronize()
    gpu_name() = string(AMDGPU.device())
else
    error("backend must be cuda or amdgpu, got $backend")
end

using MPI
MPI.Init()
comm = MPI.COMM_WORLD
n = MPI.Comm_size(comm)
rank = MPI.Comm_rank(comm)
say(msg) = (MPI.Barrier(comm); rank == 0 && (println(msg); flush(stdout)))
check(ok, what) = ok || error("rank $rank: $what returned wrong data")

counts = haskey(ENV, "GPU_MPI_DIAG_SIZES") ? parse.(Int, split(ENV["GPU_MPI_DIAG_SIZES"], ',')) :
         [512, 4096, 65536, 4 * 1024 * 1024]   # 4 KiB ... 32 MiB: eager and rendezvous protocols

if rank == 0
    println(first(split(MPI.Get_library_version(), '\n')))
    println("backend=$backend ranks=$n  MPI.has_cuda()=$(MPI.has_cuda())  MPI.has_rocm()=$(MPI.has_rocm())")
end
for r in 0:n-1   # one line per rank, in rank order
    MPI.Barrier(comm)
    r == rank && (println("  rank $rank on $(gethostname()): $(gpu_name())"); flush(stdout))
end

# 1. GPU compute, host-buffer MPI
local_sum = sum(GPUArray(fill(Int32(1), 256)))
check(MPI.Allreduce(local_sum, +, comm) == 256n, "host Allreduce")
say("PASS stage 1: GPU reduction + host-buffer Allreduce")

# 2. point-to-point with GPU buffers
for count in counts
    send = GPUArray(fill(Float64(rank), count)); recv = similar(send); gpu_sync()
    MPI.Sendrecv!(send, recv, comm; dest=mod(rank + 1, n), source=mod(rank - 1, n))
    check(all(==(mod(rank - 1, n)), Array(recv)), "Sendrecv!")
    say("PASS stage 2: GPU-buffer Sendrecv! ring $(8count) B")
end

# 3. collectives with GPU buffers
for count in counts
    buf = GPUArray(fill(Float64(rank + 1), count)); gpu_sync()
    MPI.Allreduce!(buf, +, comm)
    check(all(==(n * (n + 1) / 2), Array(buf)), "Allreduce!")
    say("PASS stage 3: GPU-buffer Allreduce! $(8count) B")
end
for count in counts
    buf = GPUArray(fill(Float64(rank == 0 ? 7 : 0), count)); gpu_sync()
    MPI.Bcast!(buf, comm; root=0)
    check(all(==(7.0), Array(buf)), "Bcast!")
    say("PASS stage 3: GPU-buffer Bcast! $(8count) B")
end
say("ALL PASS")
MPI.Finalize()
