# Run a JACC-based Julia script with different GPU launch settings for JACC's 1-D parallel_for,
# without editing JACC or the application.
#
#   julia --project=<env> jacc_launch_override.jl <script.jl> [script args...]
#
# NVIDIA (CUDA.jl):
#   JACC_MAXREGS=<n>     register cap per thread at compile time (default 0: none, JACC's default)
#   JACC_THREADS=<n>     threads per block (default 0: CUDA's occupancy calculator, JACC's default)
#   Prints registers, spill (local) bytes per thread and block size once per kernel.
# AMD (AMDGPU.jl):
#   JACC_MAXTHREADS=<n>  compile for at most n work-items per workgroup (AMDGPU `maxthreads`, like
#                        __launch_bounds__) and launch with that workgroup size (default 0: JACC's)
#
# This patches internals of JACC's GPU extensions (`_make_kernel`, `_kernel_args`,
# `_kernel_maxshmem`, `parallel_for`). Written against JACC 1.5.1 and tested with CUDA.jl 6.6 on
# A100; the AMD patch ran on MI300A with JACC 1.4.0 and 1.5.1 (AMDGPU.jl 2.13.1 and 2.9.2). Check the extension source
# (`<JACC>/ext/CUDAExt/CUDAExt.jl`, `AMDGPUExt.jl`) after a JACC update. Results of a run with a
# setting must still pass the application's own correctness checks.
#
# The patched `parallel_for` methods are adapted from JACC.jl's CUDA and AMDGPU extensions, used
# under the MIT License:
#   Copyright (c) 2023 UT-BATTELLE, LLC
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software
#   and associated documentation files (the "Software"), to deal in the Software without
#   restriction, including without limitation the rights to use, copy, modify, merge, publish,
#   distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
#   Software is furnished to do so, subject to the following conditions: The above copyright
#   notice and this permission notice shall be included in all copies or substantial portions of
#   the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
#   PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
#   LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
#   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
#   DEALINGS IN THE SOFTWARE.

import JACC
JACC.@init_backend
_setting(name) = parse(Int, get(ENV, "JACC_" * name, "0"))
const SCRIPT = abspath(popfirst!(ARGS))

if JACC.backend == "cuda"
    using CUDA
    const EXT = Base.get_extension(JACC, :CUDAExt)
    const MR = _setting("MAXREGS")
    const TH = _setting("THREADS")
    Core.eval(EXT, quote
        const _OVR_SEEN = IdSet{Any}()
        @inline _ovr_cufunction(kf, p_tt; kw...) =
            $MR > 0 ? cufunction(kf, p_tt; maxregs = $MR, kw...) : cufunction(kf, p_tt; kw...)
        @inline _make_kernel(kf::typeof(_parallel_for_cuda), kargs, ::Nothing) =
            _ovr_cufunction(kf, Tuple{Core.Typeof.(kargs)...})
        @inline function _make_kernel(kf::typeof(_parallel_for_cuda), kargs, kname::AbstractString)
            isdigit(first(kname)) && (kname = "k_" * kname)
            return _ovr_cufunction(kf, Tuple{Core.Typeof.(kargs)...}; name = kname)
        end
        _ovr_threads(kernel, N, shmem) =
            min(N, $TH > 0 ? $TH : CUDA.launch_configuration(kernel.fun; shmem = shmem).threads)
        function _ovr_report(f, kernel, threads)
            T = typeof(f)
            T in _OVR_SEEN && return
            push!(_OVR_SEEN, T)
            println("launch kernel regs=", CUDA.registers(kernel), " local_bytes=", CUDA.memory(kernel).local,
                    " threads=", threads, " f=", first(string(T), 80))
        end
        function JACC.parallel_for(f, ::CUDATag, N::Integer, x...; name = nothing)
            kargs = _kernel_args(N, f, x...)
            kernel, shmem = _kernel_maxshmem(_parallel_for_cuda, kargs, name)
            threads = _ovr_threads(kernel, N, shmem)
            _ovr_report(f, kernel, threads)
            kernel(kargs...; threads = threads, blocks = cld(N, threads), shmem = shmem)
            CUDA.synchronize()
        end
        function JACC.parallel_for(f, spec::LaunchSpec{CUDABackend}, N::Integer, x...; name = nothing)
            kargs = _kernel_args(N, f, x...)
            kernel, shmem = _kernel_maxshmem(_parallel_for_cuda, kargs, name)
            spec.shmem_size < 0 && (spec.shmem_size = shmem)
            spec.threads == 0 && (spec.threads = _ovr_threads(kernel, N, spec.shmem_size))
            spec.blocks == 0 && (spec.blocks = cld(N, spec.threads))
            _ovr_report(f, kernel, spec.threads)
            kernel(kargs...; threads = spec.threads, blocks = spec.blocks, shmem = spec.shmem_size,
                   stream = spec.stream)
            spec.sync && CUDA.synchronize(spec.stream)
            return nothing
        end
    end)
    println("jacc_launch_override: CUDA maxregs=$(MR > 0 ? MR : "none") threads=$(TH > 0 ? TH : "auto")")
elseif JACC.backend == "amdgpu"
    using AMDGPU
    const EXT = Base.get_extension(JACC, :AMDGPUExt)
    const MT = _setting("MAXTHREADS")
    if MT > 0
        # JACC 1.4 dispatches on AMDGPUBackend, JACC 1.5 on AMDGPUTag.
        const TAG = isdefined(EXT, :AMDGPUTag) ? EXT.AMDGPUTag : EXT.AMDGPUBackend
        Core.eval(EXT, quote
            @inline _make_kernel(kf::typeof(_parallel_for_amdgpu), kargs, ::Nothing) =
                AMDGPU.hipfunction(kf, Tuple{Core.Typeof.(kargs)...}; maxthreads = $MT)
            @inline _make_kernel(kf::typeof(_parallel_for_amdgpu), kargs, kname::AbstractString) =
                AMDGPU.hipfunction(kf, Tuple{Core.Typeof.(kargs)...}; maxthreads = $MT, name = kname)
            function JACC.parallel_for(f, ::$TAG, N::Integer, x...; name = nothing)
                kargs = _kernel_args(N, f, x...)
                kernel, shmem = _kernel_maxshmem(_parallel_for_amdgpu, kargs, name)
                threads = min(N, $MT)
                kernel(kargs...; groupsize = threads, gridsize = cld(N, threads), shmem = shmem)
                AMDGPU.synchronize()
            end
            function JACC.parallel_for(f, spec::LaunchSpec{AMDGPUBackend}, N::Integer, x...; name = nothing)
                kargs = _kernel_args(N, f, x...)
                kernel, shmem = _kernel_maxshmem(_parallel_for_amdgpu, kargs, name)
                spec.shmem_size < 0 && (spec.shmem_size = shmem)
                spec.threads == 0 && (spec.threads = min(N, $MT))
                spec.blocks == 0 && (spec.blocks = cld(N, spec.threads))
                kernel(kargs...; groupsize = spec.threads, gridsize = spec.blocks,
                       shmem = spec.shmem_size, stream = spec.stream)
                spec.sync && AMDGPU.synchronize(spec.stream)
                return nothing
            end
        end)
    end
    println("jacc_launch_override: AMDGPU maxthreads=$(MT > 0 ? MT : "JACC default")")
else
    println("jacc_launch_override: backend $(JACC.backend) has no launch settings; running unchanged")
end

include(SCRIPT)
