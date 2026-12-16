module GradedArraysMooncakeExt

using GradedArrays: AbstractGradedOneTo, AbstractOrientedSector, FusedGradedDiagonal,
    FusedGradedMatrix, FusedGradedOneToData, FusedGradedVector, GradedArray,
    GradedOneToData, SectorDataLayout, SectorOneTo
using LinearAlgebra: LinearAlgebra
using Mooncake: Mooncake, @foldable, @is_primitive, CoDual, MinimalCtx, NoFData, NoRData,
    NoTangent, primal, tangent, zero_fcodual
using Random: AbstractRNG

# Axes, sectors and data layouts are discrete.
for T in (
        :AbstractGradedOneTo, :AbstractOrientedSector, :FusedGradedOneToData,
        :GradedOneToData, :SectorDataLayout, :SectorOneTo,
    )
    @eval Mooncake.tangent_type(::Type{<:$T}) = NoTangent
end

# Like TensorKit's `TensorMap`, the graded array types are their own tangent types: the tangent
# has the primal's axes and a buffer holding the tangent of the primal's buffer. So a gradient can
# be converted to a `TensorMap` with `to_tensormap`, and its inner product is the one of the
# primal, which weighs each block by the quantum dimension of its sector. The methods below are
# the interface listed in Mooncake's guide to custom tangent types
# (`docs/src/developer_documentation/custom_tangent_type.md` in Mooncake.jl).

for F in (:FusedGradedMatrix, :FusedGradedVector, :FusedGradedDiagonal)
    @eval @foldable function Mooncake.tangent_type(
            ::Type{$F{T, S, V, I}}
        ) where {T, S, V, I}
        TV = Mooncake.tangent_type(V)
        TV === NoTangent && return NoTangent
        return $F{eltype(TV), S, TV, I}
    end
end
@foldable function Mooncake.tangent_type(
        ::Type{GradedArray{T, S, N, NC, ND, M, I}}
    ) where {T, S, N, NC, ND, M, I}
    TM = Mooncake.tangent_type(M)
    TM === NoTangent && return NoTangent
    return GradedArray{eltype(TM), S, N, NC, ND, TM, I}
end

# `buffer` is the storage of each type, and `setbuffer` a copy on new storage with the same axes.
buffer(m::FusedGradedMatrix) = m.buffer
buffer(v::FusedGradedVector) = v.buffer
buffer(d::FusedGradedDiagonal) = buffer(d.diag)
buffer(a::GradedArray) = buffer(a.matricized)

function setbuffer(m::FusedGradedMatrix, b)
    b === m.buffer && return m
    return FusedGradedMatrix(b, m.axis_codomain, m.axis_domain, m.datalayout)
end
function setbuffer(v::FusedGradedVector, b)
    b === v.buffer && return v
    return FusedGradedVector(b, v.axis, v.datalayout)
end
function setbuffer(d::FusedGradedDiagonal, b)
    b === buffer(d) && return d
    return FusedGradedDiagonal(setbuffer(d.diag, b))
end
function setbuffer(a::GradedArray, b)
    b === buffer(a) && return a
    return GradedArray(setbuffer(a.matricized, b), a.axes_codomain, a.axes_domain)
end

for T in (:FusedGradedMatrix, :FusedGradedVector, :FusedGradedDiagonal, :GradedArray)
    @eval begin
        @foldable Mooncake.tangent_type(::Type{X}, ::Type{NoRData}) where {X <: $T} = X
        @foldable Mooncake.fdata_type(::Type{X}) where {X <: $T} = X
        @foldable Mooncake.rdata_type(::Type{<:$T}) = NoRData
        Mooncake.tangent(x::$T, ::NoRData) = x
        Mooncake.to_cr_tangent(x::$T) = x

        # Matrix factorization rules get the primal and tangent through `arrayify`.
        Mooncake.arrayify(x_dx::CoDual{<:$T}) = (primal(x_dx), tangent(x_dx))
        Mooncake.arrayify(x::$T, dx::$T) = (x, dx)

        function Mooncake.zero_tangent_internal(x::$T, c::Mooncake.MaybeCache)
            Mooncake.tangent_type(typeof(x)) === NoTangent && return NoTangent()
            return setbuffer(x, Mooncake.zero_tangent_internal(buffer(x), c))
        end
        function Mooncake.randn_tangent_internal(
                rng::AbstractRNG, x::$T, c::Mooncake.MaybeCache
            )
            Mooncake.tangent_type(typeof(x)) === NoTangent && return NoTangent()
            return setbuffer(x, Mooncake.randn_tangent_internal(rng, buffer(x), c))
        end
        function Mooncake.set_to_zero_internal!!(c::Mooncake.SetToZeroCache, x::$T)
            return setbuffer(x, Mooncake.set_to_zero_internal!!(c, buffer(x)))
        end
        function Mooncake.increment!!(x::$T, y::$T)
            return setbuffer(x, Mooncake.increment!!(buffer(x), buffer(y)))
        end
        function Mooncake.increment_internal!!(c::Mooncake.IncCache, x::$T, y::$T)
            return setbuffer(x, Mooncake.increment_internal!!(c, buffer(x), buffer(y)))
        end

        function Mooncake._add_to_primal_internal(
                c::Mooncake.MaybeCache, p::$T, t::$T, unsafe::Bool
            )
            b = Mooncake._add_to_primal_internal(c, buffer(p), buffer(t), unsafe)
            return setbuffer(p, b)
        end
        function Mooncake.tangent_to_primal_internal!!(p::$T, t::$T, c::Mooncake.MaybeCache)
            return setbuffer(
                p,
                Mooncake.tangent_to_primal_internal!!(buffer(p), buffer(t), c)
            )
        end
        function Mooncake.primal_to_tangent_internal!!(t::$T, p::$T, c::Mooncake.MaybeCache)
            return setbuffer(
                t,
                Mooncake.primal_to_tangent_internal!!(buffer(t), buffer(p), c)
            )
        end

        function Mooncake._dot_internal(::Mooncake.MaybeCache, t::$T, s::$T)
            return Float64(real(LinearAlgebra.dot(t, s)))
        end
        function Mooncake._scale_internal(c::Mooncake.MaybeCache, a::Float64, t::$T)
            return setbuffer(t, Mooncake._scale_internal(c, a, buffer(t)))
        end

        function Mooncake.TestUtils.populate_address_map_internal(
                m::Mooncake.TestUtils.AddressMap, p::$T, t::$T
            )
            return Mooncake.TestUtils.populate_address_map_internal(m, buffer(p), buffer(t))
        end
        @inline Mooncake.TestUtils.__get_data_field(x::$T, n) = getfield(x, n)
        function Mooncake.__verify_fdata_value(c::IdDict{Any, Nothing}, p::$T, t::$T)
            axes(p) == axes(t) || throw(
                Mooncake.InvalidFDataException(
                    lazy"primal has axes $(axes(p)) but tangent has axes $(axes(t))"
                )
            )
            return Mooncake.__verify_fdata_value(c, buffer(p), buffer(t))
        end
    end
end

# Field access and construction
# -----------------------------
# Mooncake differentiates field access and construction of a struct through its own structural
# tangent, which these types don't use, so both get rules. A field's tangent is the same field of
# the tangent, or `NoTangent` for the axes and layouts. The storage tangent is shared rather than
# copied, so a pullback has nothing to accumulate.

fieldvalue(x, ::Val{F}) where {F} = getfield(x, F)
fieldvalue(x, f::Union{Int, Symbol}) = getfield(x, f)

function rrule_getfield(x_dx::CoDual, f, nargs::Int)
    x = primal(x_dx)
    value = fieldvalue(x, f)
    dvalue = if Mooncake.tangent_type(typeof(value)) === NoTangent
        NoFData()
    else
        fieldvalue(tangent(x_dx), f)
    end
    getfield_pullback(::NoRData) = ntuple(Returns(NoRData()), nargs)
    return CoDual(value, dvalue), getfield_pullback
end

function rrule_new(::Type{P}, fields::CoDual...) where {P}
    x = Mooncake._new_(P, map(primal, fields)...)
    T = Mooncake.tangent_type(P)
    new_pullback(::NoRData) = ntuple(Returns(NoRData()), length(fields) + 2)
    T === NoTangent && return zero_fcodual(x), new_pullback
    dfields = map(f -> tangent(f) isa NoFData ? primal(f) : tangent(f), fields)
    return CoDual(x, Mooncake._new_(T, dfields...)), new_pullback
end

for T in (:FusedGradedMatrix, :FusedGradedVector, :FusedGradedDiagonal, :GradedArray)
    @eval begin
        @is_primitive MinimalCtx Tuple{typeof(Mooncake.lgetfield), <:$T, Val}
        @is_primitive MinimalCtx Tuple{typeof(Mooncake.lgetfield), <:$T, Val, Val}
        @is_primitive MinimalCtx Tuple{typeof(getfield), <:$T, Union{Int, Symbol}}
        @is_primitive MinimalCtx Tuple{typeof(getfield), <:$T, Union{Int, Symbol}, Any}
        function Mooncake.rrule!!(
                ::CoDual{typeof(Mooncake.lgetfield)}, x_dx::CoDual{<:$T}, f::CoDual
            )
            return rrule_getfield(x_dx, primal(f), 3)
        end
        function Mooncake.rrule!!(
                ::CoDual{typeof(Mooncake.lgetfield)}, x_dx::CoDual{<:$T}, f::CoDual,
                order::CoDual
            )
            return rrule_getfield(x_dx, primal(f), 4)
        end
        function Mooncake.rrule!!(::CoDual{typeof(getfield)}, x_dx::CoDual{<:$T}, f::CoDual)
            return rrule_getfield(x_dx, primal(f), 3)
        end
        function Mooncake.rrule!!(
                ::CoDual{typeof(getfield)}, x_dx::CoDual{<:$T}, f::CoDual, order::CoDual
            )
            return rrule_getfield(x_dx, primal(f), 4)
        end

        @is_primitive MinimalCtx Tuple{typeof(Mooncake._new_), Type{<:$T}, Vararg}
        function Mooncake.rrule!!(
                ::CoDual{typeof(Mooncake._new_)}, ::CoDual{Type{P}}, fields::CoDual...
            ) where {P <: $T}
            return rrule_new(P, fields...)
        end
    end
end

end
