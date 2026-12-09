# GC + UCX signal test: an allocation-heavy MPI program that forces garbage collections after MPI.Init.
# Run with 2 ranks and --threads=4. If UCX_ERROR_SIGNALS still includes SEGV, UCX catches Julia's GC safepoint
# SIGSEGV and the run dies with "Caught signal 11 (Segmentation fault: invalid permissions for mapped object)".
using MPI
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
buf = zeros(1 << 20)
for i in 1:300
    Threads.@threads for t in 1:Threads.nthreads()
        x = [rand(64) for _ in 1:20_000]
        sum(length, x)
    end
    i % 10 == 0 && GC.gc()
    MPI.Allreduce!(buf, +, comm)
end
MPI.Barrier(comm)
rank == 0 && println("gcstress ok threads=$(Threads.nthreads()) UCX_ERROR_SIGNALS=$(get(ENV, "UCX_ERROR_SIGNALS", "(unset)"))")
MPI.Finalize()
