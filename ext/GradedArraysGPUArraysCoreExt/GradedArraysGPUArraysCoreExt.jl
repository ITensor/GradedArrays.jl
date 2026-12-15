module GradedArraysGPUArraysCoreExt

using Adapt: adapt
using GPUArraysCore: AbstractGPUVector
using GradedArrays: GradedArrays, FusedGradedVector, Sector
using KernelAbstractions: @index, @kernel, get_backend
using MatrixAlgebraKit: MatrixAlgebraKit as MAK
using TensorKit: TensorKit as TK

const GPUFusedGradedVector =
    FusedGradedVector{T, <:Sector, <:AbstractGPUVector{T}} where {T}

function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByOrder)
    return MAK.findtruncated(adapt(Array, v), strategy)
end
function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByError)
    return MAK.findtruncated(adapt(Array, v), strategy)
end
function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByValue)
    return MAK.findtruncated(adapt(Array, v), strategy)
end
function MAK.findtruncated_svd(v::GPUFusedGradedVector, strategy::MAK.TruncationByValue)
    return MAK.findtruncated_svd(adapt(Array, v), strategy)
end
function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByFilter)
    return MAK.findtruncated(adapt(Array, v), strategy)
end

# TensorKit's GPU extension twists every subblock in one kernel launch, where the host loop in
# `_twist!` launches one `scale!` per subblock.
function GradedArrays._twist!(
        t::TK.TensorMap{<:Any, <:Any, <:Any, <:Any, <:AbstractGPUVector}, dims
    )
    GradedArrays._has_trivial_twist(t, dims) && return t
    return TK.twist!(t, Tuple(dims))
end

# Each subblock of `targ` is a strided copy into the same fusion-tree subblock of `tdest`, shifted
# along the concatenated legs. All of them are copied by one kernel with a thread per entry, so a
# tensor with many blocks still needs only two uploads and one launch.
function GradedArrays._concatenate!(
        tdest::TK.TensorMap{<:Any, <:Any, N₁, N₂, <:AbstractGPUVector}, targ::TK.TensorMap,
        shifts::Tuple
    ) where {N₁, N₂}
    subblocks_dest = TK.subblockstructure(tdest)
    copies = [
        begin
                sz_dest, strides_dest, offset_dest = subblocks_dest[(f₁, f₂)]
                uncoupled = (f₁.uncoupled..., f₂.uncoupled...)
                shift = ntuple(k -> get(shifts[k], uncoupled[k], 0), Val(N₁ + N₂))
                (;
                    sz, strides_src = strides, offset_src = offset, strides_dest,
                    offset_dest = offset_dest + mapreduce(*, +, shift, strides_dest; init = 0),
                )
            end
            for ((f₁, f₂), (sz, strides, offset)) in pairs(TK.subblockstructure(targ))
    ]
    nwork = sum(c -> prod(c.sz), copies; init = 0)
    iszero(nwork) && return tdest
    # The number of entries in the subblocks before each one.
    work_offsets = cumsum([0; [prod(c.sz) for c in copies[1:(end - 1)]]])
    upload(x) = copyto!(similar(tdest.data, eltype(x), length(x)), x)
    kernel! = concatenate_kernel!(get_backend(tdest.data))
    kernel!(tdest.data, targ.data, upload(copies), upload(work_offsets); ndrange = nwork)
    return tdest
end

@kernel function concatenate_kernel!(dest, src, copies, work_offsets)
    w = @index(Global, Linear) - 1
    b = searchlast(work_offsets, w)
    c = @inbounds copies[b]
    i_src, i_dest = linearindices(w - @inbounds(work_offsets[b]), c)
    @inbounds dest[i_dest] = src[i_src]
end

# The last `i` with `offsets[i] ≤ w`, for sorted `offsets`. `searchsortedlast` doesn't compile in a
# GPU kernel.
@inline function searchlast(offsets, w)
    lo, hi = 1, length(offsets)
    while lo < hi
        mid = (lo + hi + 1) >>> 1
        if @inbounds(offsets[mid]) ≤ w
            lo = mid
        else
            hi = mid - 1
        end
    end
    return lo
end

# The positions in the source and destination data of the `k`th entry (counted from 0, in
# column-major order) of the subblock copy `c`.
@inline function linearindices(k, c)
    i_src, i_dest = c.offset_src + 1, c.offset_dest + 1
    for n in 1:length(c.sz)
        k, j = divrem(k, c.sz[n])
        i_src += j * c.strides_src[n]
        i_dest += j * c.strides_dest[n]
    end
    return i_src, i_dest
end

end
