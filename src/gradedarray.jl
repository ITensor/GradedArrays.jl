# =============================================================================
#  GradedArray
# =============================================================================

using LinearAlgebra: LinearAlgebra
using Random: Random, AbstractRNG
using TensorKit: TensorKit as TK, ←

const GA = GradedArrays

"""
    GradedArray

An array over graded axes, storing only the symmetry-allowed blocks. Its legs are split into a
codomain and a domain group, so it can also be read as a map between spaces.
"""
struct GradedArray{
        T, S, N, NC, ND, M <: AbstractFusedGradedMatrix{T, S}, I <: TKS.Sector,
    } <: AbstractArray{T, N}
    matricized::M
    axes_codomain::NTuple{NC, GradedOneTo{S, I}}
    axes_domain::NTuple{ND, GradedOneTo{S, I}}

    function GradedArray(
            matricized::AbstractFusedGradedMatrix{T, S},
            axes_codomain::NTuple{NC, AbstractGradedOneTo{S}},
            axes_domain::NTuple{ND, AbstractGradedOneTo{S}}
        ) where {T, S, NC, ND}
        return new{T, S, NC + ND, NC, ND, typeof(matricized), tensorkit_sectortype(S)}(
            matricized, map(GradedOneTo, axes_codomain), map(GradedOneTo, axes_domain)
        )
    end
end
const ConjGradedArray = TA.ConjArray{<:Any, <:Any, <:GradedArray}
const DiagonalGradedArray{T, S, N, NC, ND, M <: FusedGradedDiagonal{T, S}, I} =
    GradedArray{T, S, N, NC, ND, M, I}

# Wrap a fused graded matrix as a rank-2 `GradedArray`, sharing storage.
GradedArray(m::AbstractFusedGradedMatrix) = GradedArray(m, axes_codomain(m), axes_domain(m))

# ============================  Accessors  ============================

# Domain axes are stored un-dualized, like TensorKit's `domain`. `axes` dualizes them, like
# TensorKit's `space(t, i)`.
axes_codomain(fa::GradedArray) = fa.axes_codomain
axes_domain(fa::GradedArray) = fa.axes_domain

# Kept out of line so it is not compiled into every caller.
@noinline Base.axes(fa::GradedArray) = Tuple(biaxes(fa))
# Base's fallback returns either the axis or a trailing `OneTo(1)`, a union that does not infer.
function Base.axes(fa::GradedArray, d::Integer)
    nc = ndims_codomain(fa)
    return d ≤ nc ? axes_codomain(fa)[d] : conj(axes_domain(fa)[d - nc])
end
Base.size(fa::GradedArray) = map(length, axes(fa))

# Like `TensorKit.HomSpace`, but over graded axes or sectors. The domain is given un-dualized and
# stored dualized.
bispace(codomain, domain) = BiTuple(codomain, map(conj, domain))
codomain(bt::BiTuple) = bt.t1
domain(bt::BiTuple) = map(conj, bt.t2)

TensorAlgebra.ndims_codomain(fa::GradedArray) = length(axes_codomain(fa))
TensorAlgebra.ndims_domain(fa::GradedArray) = length(axes_domain(fa))
TensorAlgebra.hasbipartition(::GradedArray) = true

TensorAlgebra.matricize(fa::GradedArray) = fa.matricized

Base.dataids(fa::GradedArray) = Base.dataids(matricize(fa))
# Unwrapping `parent` repeatedly reaches the flat storage buffer, which `TensorAlgebra.data` uses.
Base.parent(fa::GradedArray) = matricize(fa)

buffer(fa::GradedArray) = buffer(matricize(fa))
function setbuffer(fa::GradedArray, b)
    b === buffer(fa) && return fa
    return GradedArray(setbuffer(matricize(fa), b), axes_codomain(fa), axes_domain(fa))
end
function Adapt.adapt_structure(to, fa::GradedArray)
    return GradedArray(adapt(to, matricize(fa)), axes_codomain(fa), axes_domain(fa))
end

# ============================  block indexing (unique fusion)  ============================
# Unique fusion only: for a non-abelian symmetry the leg sectors of a `Block` don't determine the
# block.

function viewblock(
        a::GradedArray{T, S, N, NC, ND},
        I::Block{N}
    ) where {T, S, N, NC, ND}
    assert_block_indexing()
    require_unique_fusion(a)
    bk = Int.(Tuple(I))
    sects = ntuple(d -> eachstructureaxis(axes(a, d))[bk[d]], Val(N))
    # The block type stores its domain legs un-dualized, as `axes_domain(a)` does.
    cod = ntuple(i -> sects[i], Val(NC))
    dom = ntuple(j -> eachstructureaxis(axes_domain(a)[j])[bk[NC + j]], Val(ND))
    # Conjugate each dual leg's sector to match TensorKit's external-sector indexing.
    blockdata = to_tensormap(a)[map(r -> TKS.Sector(flip_dual(r)), sects)]
    # An axis with a repeated sector stores its blocks for that sector merged into one, so slice
    # each leg to this block's subrange of the merged block.
    all(isfusedsorted, axes(a)) && return UniqueSectorArray(blockdata, cod, dom)
    ranges = ntuple(Val(N)) do d
        g = axes(a, d)
        return only(
            invblockmergeperm(g, sectorsortperm(g), fusesectors(g))[bk[d]].indices
        )
    end
    return UniqueSectorArray(view(blockdata, ranges...), cod, dom)
end

Base.view(a::GradedArray{T, <:Any, N}, I::Block{N}) where {T, N} = viewblock(a, I)
# Disambiguate the N=1 case against the `Vararg{Block{1}, N}` method.
Base.view(a::GradedArray{T, <:Any, 1}, I::Block{1}) where {T} = viewblock(a, I)

# Defined on the concrete type to take precedence over the `Vararg` block methods, which also match
# a no-argument call at N=0.
Base.getindex(a::GradedArray{<:Any, <:Any, 0}) = TK.scalar(to_tensormap(a))
function Base.setindex!(a::GradedArray{<:Any, <:Any, 0}, value)
    fill!(only(values(sectordata(matricize(a)))), value)
    return a
end

# TODO: derive the block data type from the `FusedGradedMatrix` block type (its `D`) rather than
# hardcoding `Array{T, N}`, so non-`Array` storage (GPU, etc.) is preserved — e.g. via
# `Base.promote_op` on `view(A, ::Block)` (the actual returned block type). Also only well-defined
# for unique fusion (blocks are `UniqueSectorArray` only then); tie it to that guard.
function blocktype(::Type{<:GradedArray{T, S, N, NC, ND}}) where {T, S, N, NC, ND}
    return UniqueSectorArray{T, S, N, NC, ND, Array{T, N}}
end
blocktype(a::GradedArray) = blocktype(typeof(a))

datatype(::Type{T}) where {T <: GradedArray} = datatype(blocktype(T))
datatype(a::GradedArray) = datatype(typeof(a))
sectortype(::Type{<:GradedArray{T, S}}) where {T, S} = S

# ============================  block storage interface (unique fusion)  ============================
# Unique fusion only. Computed from the axes, since the storage is per coupled sector.
function eachblockstoredindex(a::GradedArray)
    require_unique_fusion(a)
    return allowedblocks(axes(a))
end

# A sparse array over the symmetry-allowed blocks. Accessing a symmetry-forbidden block errors.
struct GradedArrayBlocks{T, S, N, A <: GradedArray{T, S, N}} <:
    AbstractArray{UniqueSectorArray{T, S, N}, N}
    parent::A
end
BlockArrays.blocks(a::GradedArray) = GradedArrayBlocks(a)
Base.size(b::GradedArrayBlocks) = blocklength.(axes(b.parent))
Base.getindex(b::GradedArrayBlocks, I::Int...) = getindex_sparse(b, I...)
Base.setindex!(b::GradedArrayBlocks, value, I::Int...) = setindex!_sparse(b, value, I...)

function eachstoredindex(::IndexCartesian, b::GradedArrayBlocks)
    return [CartesianIndex(Int.(Tuple(bI))) for bI in eachblockstoredindex(b.parent)]
end
function storedvalues(b::GradedArrayBlocks)
    return [view(b.parent, bI) for bI in eachblockstoredindex(b.parent)]
end
function isstored(
        b::GradedArrayBlocks{<:Any, <:Any, N}, I::Vararg{Int, N}
    ) where {N}
    return Block(I...) in eachblockstoredindex(b.parent)
end
function getstoredindex(
        b::GradedArrayBlocks{<:Any, <:Any, N}, I::Vararg{Int, N}
    ) where {N}
    return view(b.parent, Block(I...))
end
function setstoredindex!(
        b::GradedArrayBlocks{<:Any, <:Any, N}, value, I::Vararg{Int, N}
    ) where {N}
    copy_sector!(view(b.parent, Block(I...)), value)
    return b
end
function getunstoredindex(
        b::GradedArrayBlocks{<:Any, <:Any, N}, I::Vararg{Int, N}
    ) where {N}
    return error("Block $(I) is not stored.")
end
function setunstoredindex!(
        b::GradedArrayBlocks{<:Any, <:Any, N}, value, I::Vararg{Int, N}
    ) where {N}
    return error("Block $(I) is not stored.")
end

# ============================  similar  ============================
# With explicit flat axes the codomain/domain split is unknown, so all axes go in the codomain.
function Base.similar(a::GradedArray, ::Type{T}) where {T}
    return GradedArray(similar(matricize(a), T), axes_codomain(a), axes_domain(a))
end
function Base.similar(
        a::GradedArray, ::Type{T},
        axes::Tuple{AbstractGradedOneTo{S}, Vararg{AbstractGradedOneTo{S}}}
    ) where {T, S}
    return TensorAlgebra.similar_map(a, T, axes, ())
end
# Otherwise Base returns a rank-0 `Array`.
function Base.similar(a::GradedArray, ::Type{T}, ::Tuple{}) where {T}
    return TensorAlgebra.similar_map(a, T, (), ())
end

# ============================  copyto!  ============================
# `bipermutedims!` bends `src` when its codomain/domain split differs from that of `dest`.
function Base.copyto!(dest::GradedArray, src::GradedArray)
    bipermutedims!(
        dest, src,
        ntuple(identity, Val(ndims_codomain(dest))),
        ntuple(i -> ndims_codomain(dest) + i, Val(ndims_domain(dest)))
    )
    return dest
end

# ============================  ==  ============================
# Unlike for a `TensorMap`, the codomain/domain split is not part of the identity, so `b` is
# rematricized to the split of `a`.
function Base.:(==)(a::GradedArray, b::GradedArray)
    axes(a) == axes(b) || return false
    return matricize(a) == matricize(b, Val(ndims_codomain(a)))
end

# ============================  dot  ============================
# `b` is rematricized to `a`'s split so the coupled blocks line up.
function LinearAlgebra.dot(a::GradedArray, b::GradedArray)
    axes(a) == axes(b) ||
        throw(DimensionMismatch("dot axes mismatch: a $(axes(a)), b $(axes(b))"))
    return LinearAlgebra.dot(matricize(a), matricize(b, Val(ndims_codomain(a))))
end
# A lazy conjugate is materialized first, since with fermionic sectors its data is not the elementwise
# `conj` of its parent's data, and graded arrays do not broadcast `==`.
# TODO: Apply the fermion sign in place to avoid the copies, using the conjugation sign `s` of each
# sector shared with the permute kernel: compare and multiply `s * conj` of the parent's data. For a
# `GradedArray` this runs over the unfused blocks, since with fermions the sign differs between the
# blocks merged into one fused block.
for (C, A) in ((:ConjSectorArray, :AbstractSectorArray), (:ConjGradedArray, :GradedArray))
    @eval begin
        Base.:(==)(a::$C, b::$A) = copy(a) == b
        Base.:(==)(a::$A, b::$C) = a == copy(b)
        LinearAlgebra.dot(a::$C, b::$A) = LinearAlgebra.dot(copy(a), b)
        LinearAlgebra.dot(a::$A, b::$C) = LinearAlgebra.dot(a, copy(b))
    end
end
# With fermionic sectors the fill is written back through `copyto!`, which applies the sign.
for C in (:ConjSectorArray, :ConjGradedArray)
    @eval function Base.fill!(a::$C, v)
        # TODO: Avoid the copy by filling the parent with `conj(v)` and then applying the
        # conjugation sign of each sector in place, the way `twist!` applies its phases.
        TKS.BraidingStyle(sectortype(a)) isa TKS.Fermionic &&
            return copyto!(a, fill!(copy(a), v))
        fill!(parent(a), conj(v))
        return a
    end
end

# `LinearAlgebra.normalize` scalar-indexes to infer its result eltype.
function LinearAlgebra.normalize(a::GradedArray, p::Real = 2)
    return a / LinearAlgebra.norm(a, p)
end

# ============================  permutedims  ============================
# Base's generic `permutedims` would drop the fermion signs.
function Base.permutedims(a::GradedArray{<:Any, <:Any, N}, perm) where {N}
    dest_axes = ntuple(i -> axes(a)[perm[i]], Val(N))
    return permutedims!(similar(a, dest_axes), a, perm)
end
function Base.permutedims!(
        y::GradedArray{<:Any, <:Any, N}, x::GradedArray{<:Any, <:Any, N}, perm
    ) where {N}
    TensorAlgebra.permutedimsconjadd!(y, false, x, perm, true, false)
    return y
end

# ============================  conj  ============================
# `conj` dualizes the axes and applies the fermion phase, so it is not the identity for a real
# eltype as Base's `conj` would have it.
Base.conj(a::GradedArray) = Base.Broadcast.broadcast_preserving_zero_d(conj, a)

# ============================  matrix operations (guarded)  ============================
# These would fall through to the generic `AbstractArray` methods, which scalar-index into a dense
# result.
Base.adjoint(A::GradedArray) = _matrix_op_error(adjoint, A)
Base.transpose(A::GradedArray) = _matrix_op_error(transpose, A)
Base.:*(A::GradedArray, B::GradedArray) = _matrix_op_error(*, A)
LinearAlgebra.tr(A::GradedArray) = _matrix_op_error(LinearAlgebra.tr, A)
MAK.one!(A::GradedArray) = _matrix_op_error(MAK.one!, A)
LinearAlgebra.isdiag(A::GradedArray) = _matrix_op_error(LinearAlgebra.isdiag, A)
LinearAlgebra.istriu(A::GradedArray) = _matrix_op_error(LinearAlgebra.istriu, A)
LinearAlgebra.istril(A::GradedArray) = _matrix_op_error(LinearAlgebra.istril, A)
LinearAlgebra.isposdef(A::GradedArray) = _matrix_op_error(LinearAlgebra.isposdef, A)
for f in TensorAlgebra.MATRIX_FUNCTIONS
    @eval Base.$f(A::GradedArray) = _matrix_op_error($f, A)
end

# ============================  TensorMap conversion  ============================

"""
    TK.TensorMap(fa::GradedArray)

Convert a `GradedArray` to a `TK.TensorMap` with the same codomain and domain. This copies the
data.
"""
function TK.TensorMap(fa::GradedArray)
    # From the sector type rather than a leg, so that a rank-0 array with no legs works too.
    Sp = typeof(ElementarySpace(trivial_gradedrange(sectortype(fa))))
    codsp = mapreduce(
        ElementarySpace ∘ fusesectors,
        TK.:⊗,
        axes_codomain(fa);
        init = one(Sp)
    )
    domsp =
        mapreduce(ElementarySpace ∘ fusesectors, TK.:⊗, axes_domain(fa); init = one(Sp))
    return copy!(TK.TensorMap{eltype(fa)}(undef, codsp, domsp), fa)
end

"""
    GradedArray(t::TK.AbstractTensorMap)

Build a `GradedArray` from a `TensorMap`, taking the per-leg external axes from its codomain
and domain spaces. This copies the data.
"""
function GradedArray(t::TK.AbstractTensorMap)
    axes_codomain = map(GradedOneTo, Tuple(TK.codomain(t)))
    axes_domain = map(GradedOneTo, Tuple(TK.domain(t)))
    return copy!(GradedArray{eltype(t)}(undef, axes_codomain, axes_domain), t)
end
GradedArray(t::TK.TensorMap) = copy(to_gradedarray(t))

function Base.copy!(m::FusedGradedMatrix, t::TK.AbstractTensorMap{<:Any, <:Any, 1, 1})
    msd = sectordata(m)
    for c in TK.blocksectors(t)
        copy!(msd[Sector(c)], TK.block(t, c))
    end
    return m
end

function Base.copy!(t::TK.AbstractTensorMap{<:Any, <:Any, 1, 1}, m::FusedGradedMatrix)
    for (c, b) in pairs(sectordata(m))
        copy!(TK.block(t, TKS.Sector(c)), b)
    end
    return t
end

function Base.copy!(a::GradedArray, t::TK.AbstractTensorMap)
    (TK.numout(t) == ndims_codomain(a) && TK.numin(t) == ndims_domain(a)) ||
        throw(DimensionMismatch("TensorMap codomain/domain does not match the GradedArray"))
    asd = sectordata(matricize(a))
    for c in TK.blocksectors(t)
        copy!(asd[Sector(c)], TK.block(t, c))
    end
    return a
end

function Base.copy!(t::TK.AbstractTensorMap, a::GradedArray)
    (TK.numout(t) == ndims_codomain(a) && TK.numin(t) == ndims_domain(a)) ||
        throw(DimensionMismatch("TensorMap codomain/domain does not match the GradedArray"))
    for (c, b) in pairs(sectordata(matricize(a)))
        copy!(TK.block(t, TKS.Sector(c)), b)
    end
    return t
end

# ============================  construction from axes  ============================

# The domain axes are given un-dualized. A rank-0 array needs `S` given explicitly.
function GradedArray{T}(
        ::UndefInitializer, axes_codomain::Tuple, axes_domain::Tuple
    ) where {T}
    S = sectortype(first((axes_codomain..., axes_domain...)))
    return GradedArray{T, S}(undef, axes_codomain, axes_domain)
end

function GradedArray{T, S}(
        ::UndefInitializer, axes_codomain::Tuple, axes_domain::Tuple
    ) where {T, S}
    m = FusedGradedMatrix{T}(undef, fuseaxes(S, axes_codomain), fuseaxes(S, axes_domain))
    return GradedArray(m, axes_codomain, axes_domain)
end

# The sector type is read from the prototype, since both axis tuples may be empty (rank 0).
function TensorAlgebra.similar_map(
        fa::GradedArray, ::Type{T},
        axes_codomain::Tuple{Vararg{AbstractGradedOneTo}},
        axes_domain::Tuple{Vararg{AbstractGradedOneTo}}
    ) where {T}
    S = sectortype(fa)
    codomain = fuseaxes(S, axes_codomain)
    domain = fuseaxes(S, axes_domain)
    m = similar(matricize(fa), T, codomain, domain)
    return GradedArray(m, axes_codomain, axes_domain)
end

for f! in (:rand!, :randn!)
    @eval begin
        Random.$f!(rng::AbstractRNG, fa::GradedArray) = (Random.$f!(rng, matricize(fa)); fa)
        Random.$f!(fa::GradedArray) = Random.$f!(Random.default_rng(), fa)
    end
end

# ============================  in-place primitives / algebra  ============================

TensorAlgebra.zero!(fa::GradedArray) = (zero!(matricize(fa)); fa)
TensorAlgebra.scale!(fa::GradedArray, α::Number) = (scale!(matricize(fa), α); fa)
function LinearAlgebra.rmul!(fa::GradedArray, α::Number)
    LinearAlgebra.rmul!(matricize(fa), α)
    return fa
end
function LinearAlgebra.lmul!(α::Number, fa::GradedArray)
    LinearAlgebra.lmul!(α, matricize(fa))
    return fa
end
# For non-abelian sectors the blocks are stored in a fusion basis that depends on the
# codomain/domain split, and changing the split recouples entries in a way that preserves only the
# 2-norm. The fused types define their own dense form in the coupled basis, so they allow any `p`.
function LinearAlgebra.norm(fa::GradedArray, p::Real = 2)
    (p == 2 || isuniquefusion(fa)) || throw(
        ArgumentError(
            "`norm(a, p)` with `p ≠ 2` depends on the codomain/domain split for a non-abelian " *
                "sector type. Use `p = 2` or convert to a dense array."
        )
    )
    return LinearAlgebra.norm(matricize(fa), p)
end
Base.fill!(fa::GradedArray, v) = (fill!(matricize(fa), v); fa)
Base.iszero(fa::GradedArray) = iszero(matricize(fa))

# ============================  reductions  ============================
# Ambiguous, since reducing over `Array(a)` and over `matricize(a)` differ for non-abelian fusion.
function Base.mapreduce(f, op, a::GradedArray; kwargs...)
    return error(
        "Elementwise reductions are not defined for a `GradedArray`: reduce explicitly over " *
            "`Array(a)` for the dense array, or over `matricize(a)` for the fused matrix (these " *
            "differ for non-abelian fusion)."
    )
end

# Not through `similar` with flat axes, which would lose the codomain/domain split.
function Base.copy(fa::GradedArray)
    return GradedArray(copy(matricize(fa)), axes_codomain(fa), axes_domain(fa))
end

# Sort each axis by sector and merge repeated sectors. The stored data is unchanged, since it is
# keyed by coupled sector.
function fusesectors(a::GradedArray)
    return GradedArray(
        copy(matricize(a)),
        map(fusesectors, axes_codomain(a)),
        map(fusesectors, axes_domain(a))
    )
end

function Base.real(fa::GradedArray)
    return GradedArray(real(matricize(fa)), axes_codomain(fa), axes_domain(fa))
end
function Base.imag(fa::GradedArray)
    return GradedArray(imag(matricize(fa)), axes_codomain(fa), axes_domain(fa))
end

Base.:+(a::GradedArray, b::GradedArray) = a .+ b
Base.:-(a::GradedArray, b::GradedArray) = a .- b

# ============================  broadcasting  ============================

struct GradedStyle{N} <: AbstractGradedStyle{N} end
GradedStyle{N}(::Val{M}) where {N, M} = GradedStyle{M}()

function BC.BroadcastStyle(::Type{<:GradedArray{<:Any, <:Any, N}}) where {N}
    return GradedStyle{N}()
end

# Only one operand order is needed, since `result_style` tries both.
function BC.BroadcastStyle(::GradedStyle, ::AbstractFusedGradedStyle)
    return error("cannot broadcast a `GradedArray` together with a fused graded array")
end

function Base.similar(bc::BC.Broadcasted{<:GradedStyle}, elt::Type)
    lb = flattenlinear(bc)
    bi = biaxes(lb)
    return TensorAlgebra.similar_map(broadcast_array(lb), elt, codomain(bi), domain(bi))
end

function Base.copyto!(dest::GradedArray, bc::BC.Broadcasted{<:GradedStyle})
    return copyto!(dest, flattenlinear(bc))
end

# ============================  TensorKit conversion (zero-copy)  ============================
# `to_tensormap` and `to_gradedarray` convert between a `GradedArray` and a `TensorMap` that share
# storage.

function tensormapspace(::Type{S}, axes_codomain::Tuple, axes_domain::Tuple) where {S}
    Sp = Vect[tensorkit_sectortype(S)]
    codomain =
        mapreduce(ElementarySpace ∘ fusesectors, TK.:⊗, axes_codomain; init = one(Sp))
    domain =
        mapreduce(ElementarySpace ∘ fusesectors, TK.:⊗, axes_domain; init = one(Sp))
    return codomain ← domain
end

to_tensormap(a::GradedArray) = to_tensormap(matricize(a), axes_codomain(a), axes_domain(a))
function to_tensormap(m::AbstractFusedGradedMatrix)
    return to_tensormap(m, axes_codomain(m), axes_domain(m))
end
function to_tensormap(m::FusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple)
    # The inner constructor, since inferring the outer ones' dense-array branch is slow to compile.
    V = tensormapspace(sectortype(m), axes_codomain, axes_domain)
    TT = TK.tensormaptype(
        TK.spacetype(V), length(axes_codomain), length(axes_domain), typeof(m.buffer)
    )
    return TT(m.buffer, V)
end
function to_tensormap(d::FusedGradedDiagonal, axes_codomain::Tuple, axes_domain::Tuple)
    return TK.DiagonalTensorMap(
        MAK.diagview(d).buffer, ElementarySpace(fusesectors(only(axes_codomain)))
    )
end
# MatrixAlgebraKit's pushforwards of the values-only factorizations wrap the tangent of the values
# in a `Diagonal`, where its pullbacks use `MAK.diagonal`. This can go once they use
# `MAK.diagonal` too.
function to_tensormap(d::Diagonal{<:Any, <:FusedGradedVector})
    return to_tensormap(FusedGradedDiagonal(d.diag))
end
# `adjoint` swaps codomain and domain back.
function to_tensormap(m::AdjointFusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple)
    return adjoint(to_tensormap(parent(m), axes_domain, axes_codomain))
end

function to_gradedarray(t::TK.TensorMap)
    axes_codomain = map(GradedOneTo, Tuple(TK.codomain(t)))
    axes_domain = map(GradedOneTo, Tuple(TK.domain(t)))
    S = sectortype(first((axes_codomain..., axes_domain...)))
    m = FusedGradedMatrix(t.data, fuseaxes(S, axes_codomain), fuseaxes(S, axes_domain))
    return GradedArray(m, axes_codomain, axes_domain)
end

# ============================  bipermutedimsconjadd! (permute primitive)  ============================

function TensorAlgebra.bipermutedimsconjadd!(
        y::GradedArray, isconj::Bool, x::GradedArray,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    # Dispatched at run time, so TensorKit's permutation only compiles when a call actually
    # permutes, and not for every caller that has a permuting branch.
    Base.inferencebarrier(TensorAlgebra.bipermutedimsconjadd!)(
        to_tensormap(y), isconj, to_tensormap(x), perm_codomain, perm_domain, α, β
    )
    return y
end
function TensorAlgebra.bipermutedimsopadd!(
        y::GradedArray, op, x::GradedArray,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    return TensorAlgebra.bipermutedimsconjadd!(
        y, TA.isopconj(op), x, perm_codomain, perm_domain, α, β
    )
end
# The destination of a fused matrix permute that fused storage can't hold.
function TensorAlgebra.bipermutedimsconjadd!(
        y::GradedArray, isconj::Bool, x::AbstractFusedGradedMatrix,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    return TensorAlgebra.bipermutedimsconjadd!(
        y, isconj, GradedArray(x, axes_codomain(x), axes_domain(x)), perm_codomain,
        perm_domain, α, β
    )
end
function TensorAlgebra.bipermutedimsopadd!(
        y::GradedArray, op, x::AbstractFusedGradedMatrix,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    return TensorAlgebra.bipermutedimsconjadd!(
        y, TA.isopconj(op), x, perm_codomain, perm_domain, α, β
    )
end

# ============================  fermionic twist  ============================
# The contraction twist folded into the permutation's recoupling coefficients by TensorKit, so the
# twisted factor is written in one pass instead of a permute followed by a twist.
function twisted_matricizeconj(
        isconj::Bool, a::GradedArray, perm_codomain, perm_domain, side::Symbol
    )
    side in (:codomain, :domain) ||
        throw(ArgumentError("`side` must be `:codomain` or `:domain`, got `$(repr(side))`"))
    dest = TA.allocate_output(
        TA.permutedimsop, TA.conjop(isconj), a, perm_codomain, perm_domain
    )
    n = length(perm_codomain)
    twistmask = ntuple(ndims(dest)) do k
        return if side === :codomain
            k <= n && isdual(axes(dest, k))
        else
            k > n && !isdual(axes(dest, k))
        end
    end
    tdst, tsrc = to_tensormap(dest), to_tensormap(a)
    TK._braid!(
        tdst, tsrc, (perm_codomain, perm_domain), isconj, TK.allind(tsrc), twistmask,
        true, false, TK.TO.DefaultBackend(), TK.TO.DefaultAllocator()
    )
    return matricize(dest)
end

function TA.twist!(a::GradedArray, dims)
    TKS.BraidingStyle(sectortype(a)) isa TKS.Fermionic || return a
    _twist!(to_tensormap(a), dims)
    return a
end

function _has_trivial_twist(t::TK.AbstractTensorMap, dims)
    return all(k -> all(isone ∘ TKS.twist, TK.sectors(TK.space(t, k))), dims)
end

# `TK.twist!` without its argument checks, and scaling only the subblocks whose phase isn't one:
# `TK.twist!` copies every subblock through `tensoradd!`, which takes about twice as long.
function _twist!(t::TK.TensorMap, dims)
    _has_trivial_twist(t, dims) && return t
    N₁ = TK.numout(t)
    # By position: `StridedSubblocks` is in the order of `fusiontrees`. Iterating `TK.subblocks`
    # instead returns each element boxed, since its `iterate` is not inlined.
    blocks = TK.StridedSubblocks(t)
    for (i, (f₁, f₂)) in enumerate(TK.fusiontrees(t))
        θ = prod(
            k -> k <= N₁ ? TKS.twist(f₁.uncoupled[k]) : TKS.twist(f₂.uncoupled[k - N₁]),
            dims
        )
        isone(θ) || TK.scale!(@inbounds(blocks[i]), θ)
    end
    return t
end
# Both legs of a diagonal block carry its coupled sector, so each leg in `dims` contributes the
# twist of that sector.
function _twist!(t::TK.DiagonalTensorMap, dims)
    _has_trivial_twist(t, dims) && return t
    for (c, b) in TK.blocks(t)
        θ = TKS.twist(c)^length(dims)
        isone(θ) || TK.scale!(b, θ)
    end
    return t
end

# ============================  TensorAlgebra primitive interface  ============================

# The view is the stored matrix, so it exists only at the stored split with no operation.
function TensorAlgebra.isoutputview(
        ::typeof(TensorAlgebra.matricizeconj), isconj::Bool, a::GradedArray,
        perm_codomain, perm_domain
    )
    return !isconj && length(perm_codomain) == ndims_codomain(a) &&
        TensorAlgebra.isidentitybiperm(perm_codomain, perm_domain)
end
function TensorAlgebra.isoutputview(
        ::typeof(TensorAlgebra.matricizeop), op, a::GradedArray, perm_codomain, perm_domain
    )
    return TensorAlgebra.isoutputview(
        TensorAlgebra.matricizeconj, TA.isopconj(op), a, perm_codomain, perm_domain
    )
end
function TensorAlgebra.matricizeconjview(
        isconj::Bool, fa::GradedArray, perm_codomain, perm_domain
    )
    return matricize(fa)
end
function TensorAlgebra.matricizeopview(
        op, fa::GradedArray, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjview(TA.isopconj(op), fa, perm_codomain, perm_domain)
end
# Not `allocate_output`/`matricizeconj!`, since `permutedimsconj` already returns owned storage
# whose stored matrix is the answer.
function TensorAlgebra.matricizeconjcopy(
        isconj::Bool, fa::GradedArray, perm_codomain, perm_domain
    )
    fa_perm = TensorAlgebra.permutedimsconj(isconj, fa, perm_codomain, perm_domain)
    return matricize(fa_perm)
end
function TensorAlgebra.matricizeopcopy(
        op, fa::GradedArray, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjcopy(TA.isopconj(op), fa, perm_codomain, perm_domain)
end

function TensorAlgebra.check_input(
        ::typeof(unmatricize), m::FusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple
    )
    S = sectortype(m)
    (
        axis_codomain(m) == fuseaxes(S, axes_codomain) &&
            axis_domain(m) == fuseaxes(S, axes_domain)
    ) || throw(ArgumentError("axes do not fuse to the matrix's coupled axes"))
    return nothing
end

function TensorAlgebra.isoutputview(
        ::typeof(unmatricize), m::FusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple
    )
    return true
end
function TensorAlgebra.unmatricizeview(
        m::FusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple
    )
    check_input(unmatricize, m, axes_codomain, axes_domain)
    return GradedArray(m, axes_codomain, axes_domain)
end
function TensorAlgebra.unmatricize(
        m::FusedGradedMatrix, axes_codomain::Tuple, axes_domain::Tuple
    )
    return TensorAlgebra.unmatricizeview(m, axes_codomain, axes_domain)
end

# Unmatricizing to the diagonal's own axes keeps it diagonal.
function TensorAlgebra.check_input(
        ::typeof(unmatricize), d::FusedGradedDiagonal, axes_codomain::Tuple, axes_domain::Tuple
    )
    (GA.axes_codomain(d) == axes_codomain && GA.axes_domain(d) == axes_domain) ||
        throw(
        ArgumentError(
            "a `FusedGradedDiagonal` unmatricizes only to its own square bond axis"
        )
    )
    return nothing
end

function TensorAlgebra.isoutputview(
        ::typeof(unmatricize), d::FusedGradedDiagonal,
        axes_codomain::Tuple{<:AbstractGradedOneTo}, axes_domain::Tuple{<:AbstractGradedOneTo}
    )
    return true
end
function TensorAlgebra.unmatricizeview(
        d::FusedGradedDiagonal,
        axes_codomain::Tuple{<:AbstractGradedOneTo}, axes_domain::Tuple{<:AbstractGradedOneTo}
    )
    check_input(unmatricize, d, axes_codomain, axes_domain)
    return GradedArray(d, axes_codomain, axes_domain)
end
function TensorAlgebra.unmatricize(
        d::FusedGradedDiagonal,
        axes_codomain::Tuple{<:AbstractGradedOneTo}, axes_domain::Tuple{<:AbstractGradedOneTo}
    )
    return TensorAlgebra.unmatricizeview(d, axes_codomain, axes_domain)
end

# Any other split is not representable as a `FusedGradedDiagonal`.
function TensorAlgebra.unmatricize(
        d::FusedGradedDiagonal, axes_codomain::Tuple, axes_domain::Tuple
    )
    return unmatricize(FusedGradedMatrix(d), axes_codomain, axes_domain)
end

# Any other split of a diagonal, and a lazy adjoint, is copied into a `FusedGradedMatrix`.
function TensorAlgebra.allocate_output(
        ::typeof(unmatricize), m::AbstractFusedGradedMatrix, axes_codomain::Tuple,
        axes_domain::Tuple
    )
    dest = similar(m, eltype(m), axis_codomain(m), axis_domain(m))
    check_input(unmatricize, dest, axes_codomain, axes_domain)
    return GradedArray(dest, axes_codomain, axes_domain)
end

# ============================  contraction  ============================

# Wrap a fused matrix operand as a `GradedArray` before allocation and algorithm selection. It has
# no external axes to allocate from, and as a right factor it would skip the fermionic twist.
function TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1::AbstractFusedGradedMatrix, perm1_codomain, perm1_domain,
        a2::GradedArray, perm2_codomain, perm2_domain;
        kwargs...
    )
    return TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        GradedArray(a1), perm1_codomain, perm1_domain,
        a2, perm2_codomain, perm2_domain;
        kwargs...
    )
end
function TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1::GradedArray, perm1_codomain, perm1_domain,
        a2::AbstractFusedGradedMatrix, perm2_codomain, perm2_domain;
        kwargs...
    )
    return TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1, perm1_codomain, perm1_domain,
        GradedArray(a2), perm2_codomain, perm2_domain;
        kwargs...
    )
end
function TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        a1::AbstractFusedGradedMatrix, perm1_codomain, perm1_domain,
        a2::AbstractFusedGradedMatrix, perm2_codomain, perm2_domain;
        kwargs...
    )
    return TensorAlgebra.contractpermalign(
        perm_dest_codomain, perm_dest_domain,
        GradedArray(a1), perm1_codomain, perm1_domain,
        GradedArray(a2), perm2_codomain, perm2_domain;
        kwargs...
    )
end

# ========================  graded contraction  ========================
# For fermionic sectors, the contracted legs of one factor are twisted before matricizing, so the
# result does not depend on the contraction order. All three arrays are typed `GradedArray` so this
# method cannot be ambiguous with one that narrows a different argument.
function TensorAlgebra.contractpermconjadd!(
        ::TensorAlgebra.MatricizeContract,
        a_dest::GradedArray, biperm_dest_codomain, biperm_dest_domain,
        isconj1::Bool, a1::GradedArray, biperm1_codomain, biperm1_domain,
        isconj2::Bool, a2::GradedArray, biperm2_codomain, biperm2_domain,
        α::Number, β::Number
    )
    biperm_dest = (biperm_dest_codomain..., biperm_dest_domain...)
    invperm_codomain, invperm_domain =
        TensorAlgebra.bipartition(invperm(biperm_dest), Val(length(biperm1_codomain)))
    check_input(
        TensorAlgebra.contractpermconjadd!,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        isconj1, a1, biperm1_codomain, biperm1_domain,
        isconj2, a2, biperm2_codomain, biperm2_domain,
        α, β
    )
    (; swap, contracted1, contracted2) = matricized_contract_layout(
        a_dest, invperm_codomain, invperm_domain,
        isconj1, a1, biperm1_codomain, biperm1_domain,
        isconj2, a2, biperm2_codomain, biperm2_domain
    )
    if swap
        contractpermconjadd_layout!(
            a_dest, invperm_domain, invperm_codomain,
            isconj2, a2, biperm2_domain, contracted2,
            isconj1, a1, contracted1, biperm1_codomain,
            α, β
        )
    else
        contractpermconjadd_layout!(
            a_dest, invperm_codomain, invperm_domain,
            isconj1, a1, biperm1_codomain, contracted1,
            isconj2, a2, contracted2, biperm2_domain,
            α, β
        )
    end
    return a_dest
end
function TensorAlgebra.contractpermopadd!(
        alg::TensorAlgebra.MatricizeContract,
        a_dest::GradedArray, biperm_dest_codomain, biperm_dest_domain,
        op1, a1::GradedArray, biperm1_codomain, biperm1_domain,
        op2, a2::GradedArray, biperm2_codomain, biperm2_domain,
        α::Number, β::Number
    )
    return TensorAlgebra.contractpermconjadd!(
        alg,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        TA.isopconj(op1), a1, biperm1_codomain, biperm1_domain,
        TA.isopconj(op2), a2, biperm2_codomain, biperm2_domain,
        α, β
    )
end

# The layout of a matricized contraction that copies the fewest elements. With `swap` the
# product is `a2 * a1` instead of `a1 * a2`, and `contracted1` and `contracted2` are the
# contracted legs of `a1` and `a2`, both in `a1`'s or both in `a2`'s storage order.
function matricized_contract_layout(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, open1, contracted1,
        isconj2::Bool, a2, contracted2, open2
    )
    p = TupleTools.sortperm(contracted2)
    contracted1_alt = map(i -> contracted1[i], p)
    contracted2_alt = map(i -> contracted2[i], p)
    # `a1 * a2` with the contracted legs in `a1`'s and then in `a2`'s order, followed by `a2 * a1`
    # likewise.
    splits1 = (
        (open1, contracted1), (open1, contracted1_alt),
        (contracted1, open1), (contracted1_alt, open1),
    )
    splits2 = (
        (contracted2, open2), (contracted2_alt, open2),
        (open2, contracted2), (open2, contracted2_alt),
    )
    split_dest = (perm_dest_codomain, perm_dest_domain)
    split_dest_swapped = (perm_dest_domain, perm_dest_codomain)
    splits_dest = (split_dest, split_dest, split_dest_swapped, split_dest_swapped)
    costs = map(splits1, splits2, splits_dest) do split1, split2, split_dest
        return cost(TensorAlgebra.matricizeconj, isconj1, a1, split1...) +
            cost(TensorAlgebra.matricizeconj, isconj2, a2, split2...) +
            cost(TensorAlgebra.unmatricizeadd!, a_dest, split_dest...)
    end
    i = argmin(costs)
    return (;
        swap = i > 2,
        contracted1 = isodd(i) ? contracted1 : contracted1_alt,
        contracted2 = isodd(i) ? contracted2 : contracted2_alt,
    )
end

# The number of stored elements copied to matricize `a`, or to write the destination, through one
# split. Not `length(a)`, which counts the dense elements and can overflow for large tensors.
function cost(
        ::typeof(TensorAlgebra.matricizeconj), isconj::Bool, a, perm_codomain, perm_domain
    )
    TensorAlgebra.isoutputview(
        TensorAlgebra.matricizeconj, isconj, a, perm_codomain, perm_domain
    ) && return 0
    return length(buffer(a))
end
function cost(
        ::typeof(TensorAlgebra.unmatricizeadd!), a_dest, perm_codomain, perm_domain
    )
    TensorAlgebra.isoutputview(
        TensorAlgebra.matricizeconj, false, a_dest, perm_codomain, perm_domain
    ) && return 0
    return length(buffer(a_dest))
end

# One storage layout of the graded contraction, with `a1` and `a2` the left and right factor.
function contractpermconjadd_layout!(
        a_dest, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1, perm1_codomain, perm1_domain,
        isconj2::Bool, a2, perm2_codomain, perm2_domain,
        α, β
    )
    # The twist goes on the factor TensorKit's `blas_contract!` would pick: the one that has to be
    # copied anyway if only one does, otherwise the smaller, so it never forces an extra copy.
    twist1 = twist2 = false
    if needs_contraction_twist(isconj2, a2, perm2_codomain)
        copy1 =
            !TensorAlgebra.isoutputview(
            TensorAlgebra.matricizeconj, isconj1, a1, perm1_codomain, perm1_domain
        )
        copy2 =
            !TensorAlgebra.isoutputview(
            TensorAlgebra.matricizeconj, isconj2, a2, perm2_codomain, perm2_domain
        )
        twist1 = copy1 ⊻ copy2 ? copy1 : length(buffer(a1)) < length(buffer(a2))
        twist2 = !twist1
    end
    a1_mat = if twist1
        twisted_matricizeconj(isconj1, a1, perm1_codomain, perm1_domain, :domain)
    else
        TensorAlgebra.matricizeconj(isconj1, a1, perm1_codomain, perm1_domain)
    end
    a2_mat = if twist2
        twisted_matricizeconj(isconj2, a2, perm2_codomain, perm2_domain, :codomain)
    else
        TensorAlgebra.matricizeconj(isconj2, a2, perm2_codomain, perm2_domain)
    end
    if TensorAlgebra.isoutputview(
            TensorAlgebra.matricizeconj, false, a_dest, perm_dest_codomain, perm_dest_domain
        )
        a_dest_mat = TensorAlgebra.matricizeconjview(
            false, a_dest, perm_dest_codomain, perm_dest_domain
        )
        LinearAlgebra.mul!(a_dest_mat, a1_mat, a2_mat, α, β)
    else
        a_dest_mat = a1_mat * a2_mat
        TensorAlgebra.unmatricizeadd!(
            a_dest, a_dest_mat, perm_dest_codomain, perm_dest_domain, α, β
        )
    end
    return a_dest
end

# Whether the two axis groups hold the same axes with the same repeats, in any order. Reordering
# the factors changes the fusion trees but not the coupled sectors or their multiplicities
# (`Nsymbol` is symmetric in the two fusing sectors), so the groups fuse to an equal coupled axis
# for abelian and non-abelian sectors alike. The ordered pass comes first because in the common
# case the axes are the operand's own stored objects.
function ismultisetequal(axs1::Tuple, axs2::Tuple)
    length(axs1) == length(axs2) || return false
    all(((ax1, ax2),) -> ax1 === ax2, zip(axs1, axs2)) && return true
    return all(ax -> count(isequal(ax), axs1) == count(isequal(ax), axs2), axs1)
end

# Allocate a graded destination over the given external axes, with the domain axes un-dualized,
# reusing an operand's stored coupled axis instead of re-fusing whenever the destination side
# holds a reordering of that operand's stored codomain/domain group.
function allocate_graded(
        ::Type{T}, a1::GradedArray, a2::GradedArray,
        axes_codomain::Tuple, axes_domain::Tuple
    ) where {T}
    S = sectortype(a1)
    coupled_codomain = if ismultisetequal(axes_codomain, GA.axes_codomain(a1))
        axis_codomain(matricize(a1))
    else
        fuseaxes(S, axes_codomain)
    end
    coupled_domain = if ismultisetequal(axes_domain, GA.axes_domain(a2))
        axis_domain(matricize(a2))
    else
        fuseaxes(S, axes_domain)
    end
    m = similar(matricize(a1), T, coupled_codomain, coupled_domain)
    return GradedArray(m, axes_codomain, axes_domain)
end

# Unlike the generic method this skips the `zero!`, since every consumer overwrites the
# destination in full.
function TensorAlgebra.allocate_output(
        ::typeof(TensorAlgebra.contractpermconjscalealign),
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1::GradedArray, perm1_codomain, perm1_domain,
        isconj2::Bool, a2::GradedArray, perm2_codomain, perm2_domain,
        α
    )
    axes_codomain, axes_domain = TensorAlgebra.output_axes(
        TensorAlgebra.contractpermconjalign,
        perm_dest_codomain, perm_dest_domain,
        isconj1, a1, perm1_codomain, perm1_domain,
        isconj2, a2, perm2_codomain, perm2_domain
    )
    T = Base.promote_op(
        *, typeof(α), Base.promote_op(LinearAlgebra.matprod, eltype(a1), eltype(a2))
    )
    return allocate_graded(T, a1, a2, axes_codomain, axes_domain)
end
function TensorAlgebra.allocate_output(
        ::typeof(TensorAlgebra.contractpermopscalealign),
        perm_dest_codomain, perm_dest_domain,
        op1, a1::GradedArray, perm1_codomain, perm1_domain,
        op2, a2::GradedArray, perm2_codomain, perm2_domain,
        α
    )
    return TensorAlgebra.allocate_output(
        TensorAlgebra.contractpermconjscalealign,
        perm_dest_codomain, perm_dest_domain,
        TA.isopconj(op1), a1, perm1_codomain, perm1_domain,
        TA.isopconj(op2), a2, perm2_codomain, perm2_domain,
        α
    )
end

function TensorAlgebra.allocate_output(
        ::typeof(TensorAlgebra.bipermutedimsconjscale), isconj::Bool, src::GradedArray,
        perm_codomain::Tuple{Vararg{Int}}, perm_domain::Tuple{Vararg{Int}}, α
    )
    T = Base.promote_op(*, typeof(α), eltype(src))
    axes_codomain = map(i -> TA.conjop(isconj)(axes(src, i)), perm_codomain)
    axes_domain = map(i -> conj(TA.conjop(isconj)(axes(src, i))), perm_domain)
    return allocate_graded(T, src, src, axes_codomain, axes_domain)
end

# A fused matrix is already its own `{1,1}` matricization.
function TensorAlgebra.isoutputview(
        ::typeof(TensorAlgebra.matricizeconj), isconj::Bool, a::AbstractFusedGradedMatrix,
        perm_codomain, perm_domain
    )
    return !isconj && length(perm_codomain) == ndims_codomain(a) &&
        TensorAlgebra.isidentitybiperm(perm_codomain, perm_domain)
end
function TensorAlgebra.isoutputview(
        ::typeof(TensorAlgebra.matricizeop), op, a::AbstractFusedGradedMatrix, perm_codomain,
        perm_domain
    )
    return TensorAlgebra.isoutputview(
        TensorAlgebra.matricizeconj, TA.isopconj(op), a, perm_codomain, perm_domain
    )
end
function TensorAlgebra.matricizeconjview(
        isconj::Bool, m::AbstractFusedGradedMatrix, perm_codomain, perm_domain
    )
    return m
end
function TensorAlgebra.matricizeopview(
        op, m::AbstractFusedGradedMatrix, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjview(TA.isopconj(op), m, perm_codomain, perm_domain)
end
function TensorAlgebra.matricizeconjcopy(
        isconj::Bool, m::AbstractFusedGradedMatrix, perm_codomain, perm_domain
    )
    length(perm_codomain) == 1 || throw(
        ArgumentError(
            "a matrix-level fused array matricizes only with a single codomain leg"
        )
    )
    # A buffer copy, rather than a block-wise permute through `permutedimsconj`.
    !isconj && TensorAlgebra.isidentitybiperm(perm_codomain, perm_domain) &&
        return copy(m)
    isconj && perm_codomain == (2,) && perm_domain == (1,) &&
        return TensorAlgebra.permutedimsconj(isconj, m, perm_codomain, perm_domain)
    # A transpose has a dual codomain axis, which fused storage can't hold as is.
    return TensorAlgebra.matricizeconjcopy(
        isconj, GradedArray(m, axes_codomain(m), axes_domain(m)), perm_codomain, perm_domain
    )
end
function TensorAlgebra.matricizeopcopy(
        op, m::AbstractFusedGradedMatrix, perm_codomain, perm_domain
    )
    return TensorAlgebra.matricizeconjcopy(TA.isopconj(op), m, perm_codomain, perm_domain)
end

function TensorAlgebra.unmatricizeadd!(
        a_dest::GradedArray{<:Any, <:Any, N}, m::AbstractFusedGradedMatrix,
        invperm_codomain::Tuple{Vararg{Int}}, invperm_domain::Tuple{Vararg{Int}},
        α::Number, β::Number
    ) where {N}
    # With the identity permutation and equal coupled axes the buffers have the same layout.
    md = matricize(a_dest)
    if m isa FusedGradedMatrix && md isa FusedGradedMatrix &&
            ndims_codomain(a_dest) == length(invperm_codomain) &&
            (invperm_codomain..., invperm_domain...) == ntuple(identity, Val(N)) &&
            axis_codomain(m) == axis_codomain(md) && axis_domain(m) == axis_domain(md)
        TensorAlgebra.scaleadd!(md.buffer, m.buffer, α, β)
        return a_dest
    end
    # The permutation back follows the codomain/domain split of `a_dest`, which the graded
    # `bipermutedimsconjadd!` requires.
    axes_codomain_m = map(i -> axes(a_dest, i), invperm_codomain)
    axes_domain_m = map(i -> conj(axes(a_dest, i)), invperm_domain)
    tmp = GradedArray(m, axes_codomain_m, axes_domain_m)
    perm_dest = invperm((invperm_codomain..., invperm_domain...))
    ndims_cod_dest = ndims_codomain(a_dest)
    perm_codomain = ntuple(i -> perm_dest[i], Val(ndims_cod_dest))
    perm_domain = ntuple(i -> perm_dest[ndims_cod_dest + i], Val(N - ndims_cod_dest))
    TensorAlgebra.bipermutedimsconjadd!(
        a_dest,
        false,
        tmp,
        perm_codomain,
        perm_domain,
        α,
        β
    )
    return a_dest
end

# ============================  concatenation  ============================
# Concatenation moves no legs, so each fusion-tree subblock of an argument is copied unchanged into
# the same fusion tree of the destination, shifted along each concatenated leg by the degeneracy
# the earlier arguments have in that leg's sector. Since the result axis appends sectors in
# argument order, that shift is where the argument's part of the merged sector starts. This is
# independent of the fusion rules, and the fermionic signs need no change.

# The destination keeps the codomain/domain split of the first argument, so unpermuted arguments
# with that split are copied without being rematricized.
function TensorAlgebra.cat_similar(
        ::GradedStyle,
        ::Type{T},
        ax,
        a::GradedArray,
        args...
    ) where {T}
    nc = ndims_codomain(a)
    return TensorAlgebra.similar_map(a, T, ax[1:nc], map(conj, ax[(nc + 1):end]))
end

# An argument that is permuted, conjugated or split differently from the destination is first
# permuted into the destination's split.
function TensorAlgebra.concatenatepermconj!(dest::GradedArray, dims, args...)
    check_input(TensorAlgebra.concatenatepermconj!, dest, dims, args...)
    catdims = TensorAlgebra.dims2cat(dims)
    count(catdims) > 1 && TensorAlgebra.zero!(dest)
    nc = ndims_codomain(dest)
    targs = map(1:3:length(args)) do i
        isconj, a, perm = args[i], args[i + 1], args[i + 2]
        isconj || Tuple(perm) ≠ ntuple(identity, ndims(a)) || ndims_codomain(a) ≠ nc ||
            return to_tensormap(a)
        perm_codomain, perm_domain = TensorAlgebra.bipartition(Tuple(perm), Val(nc))
        return to_tensormap(
            TensorAlgebra.bipermutedimsconj(isconj, a, perm_codomain, perm_domain)
        )
    end
    _concatenate!(to_tensormap(dest), catdims, targs)
    return dest
end
Base._cat(dims, as::GradedArray...) = TensorAlgebra.concatenate(dims, as...)

# `targs` have the codomain/domain split of `tdest`.
function _concatenate!(tdest::TK.TensorMap, catdims, targs::AbstractVector)
    N₁ = TK.numout(tdest)
    # Per leg, the degeneracy of each sector taken by the arguments placed so far. Only
    # concatenated legs are ever updated, so the others shift by zero.
    shifts = ntuple(_ -> Dict{TK.sectortype(tdest), Int}(), Val(TK.numind(tdest)))
    for targ in targs
        _concatenate!(tdest, targ, shifts)
        W = TK.space(targ)
        for d in eachindex(catdims)
            catdims[d] || continue
            V = d ≤ N₁ ? TK.codomain(W)[d] : TK.domain(W)[d - N₁]
            for s in TK.sectors(V)
                shifts[d][s] = get(shifts[d], s, 0) + TK.dim(V, s)
            end
        end
    end
    return tdest
end

# A subblock's rows depend only on its codomain fusion tree and its columns only on its domain
# fusion tree, so the rows and columns of each block of `targ` are mapped to those of `tdest`
# separately, and each block is then copied at once.
function _concatenate!(
        tdest::TK.TensorMap{<:Any, <:Any, N₁, N₂}, targ::TK.TensorMap, shifts::Tuple
    ) where {N₁, N₂}
    codomain(t) = ntuple(k -> t[k], Val(N₁))
    domain(t) = ntuple(k -> t[N₁ + k], Val(N₂))
    blocks, blocks_dest = TK.blockstructure(targ), TK.blockstructure(tdest)
    subblocks_dest = TK.subblockstructure(tdest)
    rows = Dict(c => Vector{Int}(undef, nrows) for (c, ((nrows, _), _)) in pairs(blocks))
    cols = Dict(c => Vector{Int}(undef, ncols) for (c, ((_, ncols), _)) in pairs(blocks))
    for ((f₁, f₂), (sz, _, offset)) in pairs(TK.subblockstructure(targ))
        c = f₁.coupled
        (nrows, _), r = blocks[c]
        (nrows_dest, _), r_dest = blocks_dest[c]
        sz_dest, _, offset_dest = subblocks_dest[(f₁, f₂)]
        col, row = divrem(offset - first(r) + 1, nrows)
        col_dest, row_dest = divrem(offset_dest - first(r_dest) + 1, nrows_dest)
        uncoupled = (f₁.uncoupled..., f₂.uncoupled...)
        shift = ntuple(k -> get(shifts[k], uncoupled[k], 0), Val(N₁ + N₂))
        destindices!(
            rows[c], row, row_dest, codomain(sz), codomain(sz_dest), codomain(shift)
        )
        destindices!(cols[c], col, col_dest, domain(sz), domain(sz_dest), domain(shift))
    end
    for (c, (sz, r)) in pairs(blocks)
        (nrows_dest, _), r_dest = blocks_dest[c]
        copyblock!(tdest.data, r_dest, nrows_dest, targ.data, r, sz, rows[c], cols[c])
    end
    return tdest
end

# Copy the block of `src` stored at `r_src` (with size `size_src`) into the block of `dest` stored
# at `r_dest` (with `nrows_dest` rows), sending row `i` to row `rows[i]` and column `j` to column
# `cols[j]`. One `copyto!` per contiguous stretch of `rows` in each column is much faster than
# copying element by element. `GradedArraysGPUArraysExt` replaces the whole per-argument copy on a
# GPU.
function copyblock!(
        dest::AbstractVector, r_dest, nrows_dest, src::AbstractVector, r_src, size_src,
        rows, cols
    )
    nrows_src = first(size_src)
    # The stretches `(first row, length)` of `rows` that are contiguous in `dest`.
    stretches = Tuple{Int, Int}[]
    i = 1
    while i ≤ nrows_src
        len = 1
        while i + len ≤ nrows_src && rows[i + len] == rows[i] + len
            len += 1
        end
        push!(stretches, (i, len))
        i += len
    end
    for (j, j_dest) in enumerate(cols)
        offset_dest = first(r_dest) - 1 + (j_dest - 1) * nrows_dest
        offset_src = first(r_src) - 1 + (j - 1) * nrows_src
        for (i, len) in stretches
            copyto!(dest, offset_dest + rows[i], src, offset_src + i, len)
        end
    end
    return dest
end

# The rows (or columns) of the destination's block that the rows of a subblock of an argument go
# to. The subblock's rows start after `start` in the argument's block and its rows of the
# destination after `start_dest`. Along each leg, `sz` and `sz_dest` are the degeneracies of the
# subblock's sector and `shift` is where the argument's part of it starts.
function destindices!(indices, start, start_dest, sz, sz_dest, shift)
    lin_dest = LinearIndices(sz_dest)
    for (k, I) in enumerate(CartesianIndices(sz))
        indices[start + k] = start_dest + lin_dest[CartesianIndex(Tuple(I) .+ shift)]
    end
    return indices
end

# ============================  project (dense -> symmetric)  ============================

# The generic `projectto!` would scalar-index and error on a forbidden block.
function TensorAlgebra.projectto!(dest::GradedArray, src::AbstractArray)
    TensorAlgebra.projectto!(to_tensormap(dest), src)
    return dest
end
# A graded source holds only symmetric blocks, so it is projected block by block at the stored
# split of `dest`, for example onto the diagonal of a diagonal `dest`.
function TensorAlgebra.projectto!(dest::GradedArray, src::GradedArray)
    TensorAlgebra.projectto!(matricize(dest), matricize(src, Val(ndims_codomain(dest))))
    return dest
end

# The `TensorMap` has sorted, merged axes, so for other axes the sector blocks are moved back to
# the stored order. TensorKit's `convert(Array, t)` widens the element type by the sector scalar
# type, so convert back to `T` afterwards. This throws for an integer `T` with a non-abelian sector.
function Base.Array{T, N}(fa::GradedArray{<:Any, <:Any, N}) where {T, N}
    dense = convert(Array{T, N}, convert(Array, to_tensormap(fa)))
    all(isfusedsorted, axes(fa)) && return dense
    sortedlengths = map(g -> Vector(blocklengths(g))[sortperm(sectors(g))], axes(fa))
    invperms = ntuple(d -> Block.(invperm(sortperm(sectors(axes(fa)[d])))), Val(N))
    return parent(BlockedArray(dense, sortedlengths...)[invperms...])
end
# TensorKit's `convert(Array, t)` errors for some rank-0 eltypes, for example `Float32`, from a
# missing VectorInterface `add!` method.
Base.Array{T, 0}(fa::GradedArray{<:Any, <:Any, 0}) where {T} = fill(convert(T, fa[]))

# The dense form at codomain split `K`. Bending the legs to that split applies the fermion signs.
function TensorAlgebra.unproject(fa::GradedArray, ::Val{K}) where {K}
    N = ndims(fa)
    0 <= K <= N ||
        throw(
        ArgumentError(
            "`unproject` codomain split $K is out of range for a $N-index array"
        )
    )
    K == ndims_codomain(fa) && return Array(fa)
    fa_bent = TensorAlgebra.bipermutedims(
        fa, ntuple(identity, Val(K)), ntuple(i -> K + i, Val(N - K))
    )
    return Array(fa_bent)
end

# ============================  show  ============================

function Base.summary(io::IO, fa::GradedArray)
    print(
        io, Base.dims2string(size(fa)), " ", nameof(typeof(fa)),
        " (codomain ", ndims_codomain(fa), ", domain ", ndims_domain(fa), ")"
    )
    return nothing
end

Base.show(io::IO, fa::GradedArray) = summary(io, fa)

function Base.show(io::IO, ::MIME"text/plain", fa::GradedArray)
    summary(io, fa)
    println(io, ":")
    show_biaxes(io, fa)
    ndims(fa) == 0 || println(io)
    show(io, MIME"text/plain"(), matricize(fa))
    return nothing
end
