# ===========================================================================
#  FusedGradedDiagonal
# ===========================================================================

using LinearAlgebra: Diagonal
using MatrixAlgebraKit: MatrixAlgebraKit as MAK

# A block-diagonal matrix whose blocks are themselves diagonal, wrapping a `FusedGradedVector` of
# the diagonal entries. For example, `svd_compact` returns its singular values as one. `I` is the
# TensorKitSectors sector type corresponding to the `Sector`, used to aid conversion to and from
# TensorKit. Subject to change.
struct FusedGradedDiagonal{T, S <: Sector, V <: DenseVector{T}, I <: TKS.Sector} <:
    AbstractFusedGradedMatrix{T, S}
    diag::FusedGradedVector{T, S, V, I}
end

# Wrap a contiguous `buffer` without copying.
function FusedGradedDiagonal(buffer::DenseVector, axis::AbstractGradedOneTo)
    return FusedGradedDiagonal(FusedGradedVector(buffer, axis))
end

function FusedGradedDiagonal{T}(::UndefInitializer, axis::AbstractGradedOneTo) where {T}
    return FusedGradedDiagonal(FusedGradedVector{T}(undef, axis))
end

function FusedGradedDiagonal{T, S, V}(
        ::UndefInitializer, axis::AbstractGradedOneTo
    ) where {T, S, V}
    return FusedGradedDiagonal(FusedGradedVector{T, S, V}(undef, axis))
end

# Build from `sector => diagonal` pairs, or a `Dictionary` keyed by sector.
fusedgradeddiagonal(sectordata) = FusedGradedDiagonal(fusedgradedvector(sectordata))

# Forward `V` so the result stays on the same device.
function FusedGradedMatrix(d::FusedGradedDiagonal{T, S, V}) where {T, S, V}
    m = FusedGradedMatrix{T, S, V}(undef, axis_codomain(d), axis_domain(d))
    return copyto!(m, d)
end

# A closure rather than `Diagonal` itself, since `typeof(Diagonal)` is a `UnionAll` and the return
# type would not infer.
function sectordata(d::FusedGradedDiagonal)
    return Iterators.map(b -> Diagonal(b), sectordata(MAK.diagview(d)))
end

function setsectors(d::FusedGradedDiagonal, ss::AbstractVector)
    diag = setsectors(MAK.diagview(d), ss)
    diag === MAK.diagview(d) && return d
    return FusedGradedDiagonal(diag)
end

# ---- accessors ----

function datatype(::Type{<:FusedGradedDiagonal{T, S, V}}) where {T, S, V}
    return Diagonal{T, Base.promote_op(view, V, UnitRange{Int})}
end

axes_codomain(d::FusedGradedDiagonal) = (axis(MAK.diagview(d)),)
axes_domain(d::FusedGradedDiagonal) = (axis(MAK.diagview(d)),)

Base.dataids(d::FusedGradedDiagonal) = Base.dataids(MAK.diagview(d))
Base.parent(d::FusedGradedDiagonal) = MAK.diagview(d)
buffer(d::FusedGradedDiagonal) = buffer(d.diag)
function setbuffer(d::FusedGradedDiagonal, b)
    b === buffer(d) && return d
    return FusedGradedDiagonal(setbuffer(d.diag, b))
end
Adapt.adapt_structure(to, d::FusedGradedDiagonal) = FusedGradedDiagonal(adapt(to, d.diag))

function Base.similar(d::FusedGradedDiagonal, ::Type{T}) where {T}
    return FusedGradedDiagonal(similar(MAK.diagview(d), T))
end

LinearAlgebra.diag(d::FusedGradedDiagonal) = copy(MAK.diagview(d))
function LinearAlgebra.diag(d::FusedGradedDiagonal, k::Integer)
    return error("`diag` on a `FusedGradedDiagonal` supports only the main diagonal")
end

# Keep the diagonal of each block, dropping the entries a `FusedGradedDiagonal` can't hold.
function TensorAlgebra.projectto!(dest::FusedGradedDiagonal, src::FusedGradedMatrix)
    copyto!(MAK.diagview(dest), LinearAlgebra.diag(src))
    return dest
end

# A diagonal block and its diagonal carry the same quantum-dimension weight, so this holds for any
# fusion style.
function LinearAlgebra.dot(a::FusedGradedDiagonal, b::FusedGradedDiagonal)
    return LinearAlgebra.dot(MAK.diagview(a), MAK.diagview(b))
end
function LinearAlgebra.norm(d::FusedGradedDiagonal, p::Real = 2)
    return LinearAlgebra.norm(MAK.diagview(d), p)
end

# ---- permutation ----

# A transpose would make the codomain axis dual, which a `FusedGradedDiagonal` cannot represent.
function TensorAlgebra.permuteddims(d::FusedGradedDiagonal, perm)
    (length(perm) == 2 && TensorAlgebra.isidentityperm(perm)) || throw(
        ArgumentError(
            "permuting a `FusedGradedDiagonal` by `$perm` is not supported; only the identity permutation is allowed"
        )
    )
    return d
end

# ---- matricize ----

# A diagonal is already its own `{1,1}` matricization.
function TensorAlgebra.matricizeconjview(
        isconj::Bool, d::FusedGradedDiagonal, perm_codomain, perm_domain
    )
    return d
end
function TensorAlgebra.matricizeopview(
        op, d::FusedGradedDiagonal, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjview(TA.isopconj(op), d, perm_codomain, perm_domain)
end

# With explicit axes the result is a dense `FusedGradedMatrix`, as `similar(::Diagonal, T, dims)`
# returns a dense array.
function Base.similar(
        d::FusedGradedDiagonal, ::Type{T},
        codomain::FusedGradedOneTo{S}, domain::FusedGradedOneTo{S}
    ) where {T, S}
    datalayout = sectordatalayout(codomain, domain)
    data = similar(d.diag.buffer, T, bufferlength(datalayout))
    return FusedGradedMatrix(data, codomain, domain, datalayout)
end
# The adjoint of a diagonal is a diagonal over the same axes.
function Base.similar(
        a::AdjointFusedGradedMatrix{<:Any, <:Any, <:FusedGradedDiagonal}, ::Type{T}
    ) where {T}
    return similar(parent(a), T)
end

function TensorAlgebra.matricizeconjcopy(
        isconj::Bool, d::FusedGradedDiagonal, perm_codomain, perm_domain
    )
    length(perm_codomain) == 1 || throw(
        ArgumentError(
            "a matrix-level fused array matricizes only with a single codomain leg"
        )
    )
    !isconj && TensorAlgebra.isidentitybiperm(perm_codomain, perm_domain) &&
        return FusedGradedDiagonal(copy(MAK.diagview(d)))
    isconj && perm_codomain == (2,) && perm_domain == (1,) &&
        return TensorAlgebra.permutedimsconj(isconj, d, perm_codomain, perm_domain)
    # A transpose has a dual codomain axis, which fused storage can't hold as is.
    return TensorAlgebra.matricizeconjcopy(
        isconj, GradedArray(d, axes_codomain(d), axes_domain(d)), perm_codomain, perm_domain
    )
end
function TensorAlgebra.matricizeopcopy(
        op, d::FusedGradedDiagonal, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjcopy(TA.isopconj(op), d, perm_codomain, perm_domain)
end

function allocate_output(
        ::typeof(*), A::FusedGradedDiagonal, B::FusedGradedDiagonal
    )
    Tout = Base.promote_op(*, eltype(A), eltype(B))
    return similar(A, Tout)
end

# ---- broadcasting ----

struct FusedGradedDiagonalStyle <: AbstractFusedGradedStyle{2} end
FusedGradedDiagonalStyle(::Val{2}) = FusedGradedDiagonalStyle()

BC.BroadcastStyle(::Type{<:FusedGradedDiagonal}) = FusedGradedDiagonalStyle()

# Only one operand order is needed, since Base's `result_join` retries the reversed order.
BC.BroadcastStyle(style::FusedGradedStyle{2}, ::FusedGradedDiagonalStyle) = style

function Base.similar(bc::BC.Broadcasted{<:FusedGradedDiagonalStyle}, elt::Type)
    return similar(broadcast_array(flattenlinear(bc)), elt)
end
