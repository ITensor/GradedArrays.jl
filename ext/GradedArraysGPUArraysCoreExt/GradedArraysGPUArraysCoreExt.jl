module GradedArraysGPUArraysCoreExt

using Adapt: adapt
using GPUArraysCore: AbstractGPUVector
using GradedArrays: GradedArrays, FusedGradedDiagonal, FusedGradedMatrix, FusedGradedVector,
    GradedArray, Sector, axes_codomain, axes_domain
using MatrixAlgebraKit: MatrixAlgebraKit as MAK
using TensorAlgebra: TensorAlgebra, matricize
using TensorKit: TensorKit as TK

const GPUFusedGradedVector =
    FusedGradedVector{T, <:Sector, <:AbstractGPUVector{T}} where {T}
const GPUFusedGradedDiagonal =
    FusedGradedDiagonal{T, <:Sector, <:AbstractGPUVector{T}} where {T}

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

# TensorKit's GPU extension has no `add_transform_kernel!` for a `DiagonalTensorMap` source, so a
# device diagonal is densified, keeping its buffer type, before TensorKit permutes it.
function TensorAlgebra.bipermutedimsconjadd!(
        y::GradedArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:FusedGradedMatrix}, isconj::Bool,
        x::GradedArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:GPUFusedGradedDiagonal},
        perm_codomain, perm_domain, α::Number, β::Number
    )
    x_dense = GradedArray(FusedGradedMatrix(matricize(x)), axes_codomain(x), axes_domain(x))
    return TensorAlgebra.bipermutedimsconjadd!(
        y, isconj, x_dense, perm_codomain, perm_domain, α, β
    )
end
function TensorAlgebra.bipermutedimsopadd!(
        y::GradedArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:FusedGradedMatrix}, op,
        x::GradedArray{<:Any, <:Any, <:Any, <:Any, <:Any, <:GPUFusedGradedDiagonal},
        perm_codomain, perm_domain, α::Number, β::Number
    )
    return TensorAlgebra.bipermutedimsconjadd!(
        y, TensorAlgebra.isopconj(op), x, perm_codomain, perm_domain, α, β
    )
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
