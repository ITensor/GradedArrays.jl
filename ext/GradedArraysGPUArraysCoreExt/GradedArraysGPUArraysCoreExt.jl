module GradedArraysGPUArraysCoreExt

using Adapt: adapt
using GPUArraysCore: AbstractGPUVector
using GradedArrays: FusedGradedVector, Sector
using MatrixAlgebraKit: MatrixAlgebraKit as MAK

const GPUFusedGradedVector =
    FusedGradedVector{T, <:Sector, <:AbstractGPUVector{T}} where {T}

function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByOrder)
    return MAK.findtruncated(adapt(Array, v), strategy)
end
function MAK.findtruncated(v::GPUFusedGradedVector, strategy::MAK.TruncationByError)
    return MAK.findtruncated(adapt(Array, v), strategy)
end

end
