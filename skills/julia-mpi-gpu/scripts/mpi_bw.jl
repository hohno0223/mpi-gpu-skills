# Bidirectional MPI bandwidth between 2 ranks, mirroring a halo exchange:
# each rank posts 2 Irecv + 2 Isend of `bytes` each to its partner, then Waitall.
# Usage: mpirun -np 2 [--map-by ppr:1:node --bind-to none] julia --project=<env with CUDA, MPI> mpi_bw.jl [bytes...]
# Default sizes are the faces of 16^3x32 and 32^3x64 grids with 12 complex Float64
# values per site (and x8).
using CUDA
using MPI
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
MPI.Comm_size(comm) == 2 || error("run with exactly 2 ranks")
partner = 1 - rank
sizes = isempty(ARGS) ? (1_572_864, 12_582_912, 100_663_296) : Tuple(parse.(Int, ARGS))
rank == 0 && println("pool=", get(ENV, "JULIA_CUDA_MEMORY_POOL", "(default)"),
                     "  cuda-aware=", MPI.has_cuda())
for memory in (:cuda, :host)
    for bytes in sizes
        n = bytes ÷ 8
        alloc = memory === :cuda ? (() -> CUDA.zeros(Float64, n)) : (() -> zeros(Float64, n))
        send = (alloc(), alloc()); recv = (alloc(), alloc())
        memory === :cuda && CUDA.synchronize()
        function exchange()
            reqs = MPI.Request[]
            for i in 1:2
                push!(reqs, MPI.Irecv!(recv[i], partner, i, comm))
            end
            for i in 1:2
                push!(reqs, MPI.Isend(send[i], partner, 3 - i, comm))
            end
            MPI.Waitall(reqs)
        end
        for _ in 1:3; exchange(); end
        MPI.Barrier(comm)
        reps = bytes > 50_000_000 ? 10 : 50
        t = @elapsed for _ in 1:reps; exchange(); end
        t = MPI.Allreduce(t, max, comm) / reps
        if rank == 0
            gbps = 2 * bytes / t / 1e9   # bytes sent per rank per direction
            println(rpad("$(memory)", 6), " size=", lpad(bytes, 11), " B  time=",
                    round(1e3 * t; digits=3), " ms  per-direction=", round(gbps; digits=2), " GB/s")
        end
    end
end
MPI.Finalize()
