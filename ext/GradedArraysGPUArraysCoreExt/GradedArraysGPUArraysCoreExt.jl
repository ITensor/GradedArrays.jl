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

end
