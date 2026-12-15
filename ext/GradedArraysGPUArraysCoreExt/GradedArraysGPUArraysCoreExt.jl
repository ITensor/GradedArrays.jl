module GradedArraysGPUArraysCoreExt

using Adapt: adapt
using GPUArraysCore: AbstractGPUVector
using GradedArrays: GradedArrays, FusedGradedVector, Sector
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

# One broadcast per coupled block through device index vectors, instead of a `copyto!` per contiguous piece.
function GradedArrays.copyto_indexmaps!(
        dest::AbstractGPUVector, range_dest::AbstractUnitRange, size_dest::Tuple{Int, Int},
        src::AbstractGPUVector, range_src::AbstractUnitRange, size_src::Tuple{Int, Int},
        rowmap, colmap
    )
    block_dest = reshape(view(dest, range_dest), size_dest)
    block_src = reshape(view(src, range_src), size_src)
    rows = indices_dest(dest, rowmap, first(size_src))
    cols = indices_dest(dest, colmap, last(size_src))
    view(block_dest, rows, cols) .= block_src
    return dest
end

# The destination index of each of the `n` source indices: a range for a single entry, otherwise
# the indices copied to the device of `dest`.
function indices_dest(dest::AbstractGPUVector, indexmap, n::Int)
    isone(length(indexmap)) && return last(only(indexmap))
    indices = Vector{Int}(undef, n)
    for (s, d) in indexmap
        indices[s] .= d
    end
    return copyto!(similar(dest, Int, n), indices)
end

end
