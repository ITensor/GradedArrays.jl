using Dictionaries: Dictionaries, AbstractDictionary, Dictionary
using MappedArrays: mappedarray

# A graded axis whose sectors each appear once, in sorted order, as in a TensorKit `GradedSpace`.
#
# The sectors are stored in their TensorKitSectors form so that a `GradedSpace` can be built from
# the stored vectors without copying. `I` is the TensorKitSectors sector type corresponding to
# the `Sector`, used to aid conversion to and from TensorKit. Subject to change.
#
# The vectors are held behind one reference, so a tuple of axes stays small. Tuple code over
# inline multi-field axes is much slower to compile.
mutable struct FusedGradedOneToData{I <: TKS.Sector}
    const tensorkit_sectors::Vector{I}
    const datalengths::Vector{Int}
end
struct FusedGradedOneTo{S <: Sector, I <: TKS.Sector} <: AbstractGradedOneTo{S}
    data::FusedGradedOneToData{I}
    isdual::Bool
    global function unchecked_fusedgradedoneto(
            ::Type{S}, ::Type{I}, data, isdual
        ) where {S <: Sector, I <: TKS.Sector}
        I === tensorkit_sectortype(S) || throw(
            ArgumentError("$(I) is not the TensorKitSectors sector type of $(S)")
        )
        return new{S, I}(data, isdual)
    end
end
function TensorAlgebra.check_input(
        ::Type{FusedGradedOneTo}, tensorkit_sectors::Vector{<:TKS.Sector},
        datalengths::Vector{Int}, isdual::Bool
    )
    length(tensorkit_sectors) == length(datalengths) ||
        throw(ArgumentError("sectors and datalengths must have the same length"))
    issortedunique(tensorkit_sectors) || throw(
        ArgumentError(
            "FusedGradedOneTo sectors must be sorted and unique: $(tensorkit_sectors)"
        )
    )
    return nothing
end

# Takes any TensorKitSectors sector type, so that one other than `I` reaches the check in
# `unchecked_fusedgradedoneto`.
function FusedGradedOneTo{S, I}(
        tensorkit_sectors::AbstractVector{<:TKS.Sector}, datalengths::AbstractVector{<:Integer},
        isdual::Bool = false
    ) where {S <: Sector, I <: TKS.Sector}
    tensorkit_sectors = convert(Vector, tensorkit_sectors)
    datalengths = convert(Vector{Int}, datalengths)
    check_input(FusedGradedOneTo, tensorkit_sectors, datalengths, isdual)
    return unchecked_fusedgradedoneto(
        S, I, FusedGradedOneToData(tensorkit_sectors, datalengths), isdual
    )
end
function FusedGradedOneTo{S, I}(
        sectors::AbstractVector, datalengths::AbstractVector{<:Integer}, isdual::Bool = false
    ) where {S <: Sector, I <: TKS.Sector}
    return FusedGradedOneTo{S, I}(
        tensorkit_sectortype(S)[TKS.Sector(convert(S, s)) for s in sectors],
        collect(Int, datalengths), isdual
    )
end
function FusedGradedOneTo{S}(
        sectors::AbstractVector, datalengths::AbstractVector{<:Integer}, isdual::Bool = false
    ) where {S <: Sector}
    # A vector of mixed sectors gives an abstract `S`.
    isconcretetype(S) || throw(
        ArgumentError(
            "a graded axis is graded by one symmetry, so its sectors need one concrete \
            type, got $(S) from $(sectors)"
        )
    )
    return FusedGradedOneTo{S, tensorkit_sectortype(S)}(sectors, datalengths, isdual)
end
function FusedGradedOneTo(
        sectors::AbstractVector{S}, datalengths::AbstractVector{<:Integer},
        isdual::Bool = false
    ) where {S <: Sector}
    return FusedGradedOneTo{S}(sectors, datalengths, isdual)
end
function FusedGradedOneTo(
        tensorkit_sectors::AbstractVector{I}, datalengths::AbstractVector{<:Integer},
        isdual::Bool = false
    ) where {I <: TKS.Sector}
    return FusedGradedOneTo{gradedarrays_sectortype(I), I}(
        tensorkit_sectors, datalengths, isdual
    )
end

issortedunique(v) = all(((a, b),) -> isless(a, b), zip(v, Iterators.drop(v, 1)))

# The keys must already be sorted and unique.
function FusedGradedOneTo(
        sector_datalengths::AbstractDictionary{S, Int}, isdual::Bool = false
    ) where {S <: Sector}
    return FusedGradedOneTo(
        collect(keys(sector_datalengths)), collect(sector_datalengths), isdual
    )
end

# ========================  primitive accessors  ========================

# Callers must not mutate the stored vectors, since a `GradedSpace` built from this axis aliases
# them.
TensorAlgebra.isdual(g::FusedGradedOneTo) = g.isdual
tensorkit_sectors(g::FusedGradedOneTo) = g.data.tensorkit_sectors
# Wrapped in a closure because `mappedarray` reads a bare type argument as the element type of
# the result rather than as the function producing it. `Sector` gives the named sector type where
# there is one, so a `TensorKitSector` axis wraps the stored sectors itself.
function sectors(g::FusedGradedOneTo{S}) where {S}
    return mappedarray(c -> S <: TensorKitSector ? S(c) : Sector(c), tensorkit_sectors(g))
end
datalengths(g::FusedGradedOneTo) = g.data.datalengths
sectordatalengths(g::FusedGradedOneTo) = SortedArrayDictionary(sectors(g), datalengths(g))

# Length 0 for a sector the axis does not carry.
getsectordatalengths(g::FusedGradedOneTo, c) = get(sectordatalengths(g), c, 0)

# The block index of sector `c`. Throws for an absent sector.
function sectorindex(g::FusedGradedOneTo, c)
    (hassector, t) = gettoken(sectordatalengths(g), c)
    hassector || throw(ArgumentError("sector $c is not in the axis"))
    return t
end

# ========================  setsectors  ========================

function setsectors(g::FusedGradedOneTo{S}, ss::Vector{S}) where {S}
    return setsectors(g, tensorkit_sectortype(S)[TKS.Sector(s) for s in ss])
end

# `cs` is stored as is, so axes set from the same vector share it. The loop doubles as the check
# that `cs` covers every stored sector.
function setsectors(g::FusedGradedOneTo{S, I}, cs::Vector{I}) where {S, I}
    gl, gd = tensorkit_sectors(g), datalengths(g)
    (cs === gl || cs == gl) && return g
    lens = Vector{Int}(undef, length(cs))
    i = 1
    for k in eachindex(cs)
        if i <= length(gl) && isequal(gl[i], cs[k])
            lens[k] = gd[i]
            i += 1
        else
            lens[k] = 0
        end
    end
    i > length(gl) || throw(
        ArgumentError("sectors $(cs) do not cover the axis support $(gl)")
    )
    return FusedGradedOneTo{S, I}(cs, lens, isdual(g))
end

# ========================  dual, flip  ========================

function TensorAlgebra.dual(g::FusedGradedOneTo{S, I}) where {S, I}
    return unchecked_fusedgradedoneto(S, I, g.data, !isdual(g))
end

# Conjugating the sectors can reorder them, so they are re-sorted.
function flip(g::FusedGradedOneTo{S, I}) where {S, I}
    flipped = map(TKS.dual, tensorkit_sectors(g))
    perm = sortperm(flipped)
    return FusedGradedOneTo{S, I}(flipped[perm], datalengths(g)[perm], !isdual(g))
end

# ========================  show  ========================

# Print `dual(fusedgradedrange([...]))` so the output round-trips through the constructor.
function Base.show(io::IO, g::FusedGradedOneTo)
    isdual(g) && print(io, "dual(")
    print(io, "fusedgradedrange([")
    join(io, (s => m for (s, m) in zip(sectors(g), datalengths(g))), ", ")
    print(io, "])")
    isdual(g) && print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", g::FusedGradedOneTo)
    summary(io, g)
    isempty(g) && return nothing
    print(io, ":\n  sectors: ")
    isdual(g) && print(io, "dual.(")
    print(io, "[")
    join(io, sectors(g), ", ")
    print(io, "]")
    isdual(g) && print(io, ")")
    println(io)
    Base.print_array(io, g)
    return nothing
end

# ========================  fusedgradedrange constructors  ========================

# Construct a non-dual `FusedGradedOneTo` from `sector => multiplicity` pairs. The sectors must
# already be sorted and unique.
function fusedgradedrange(xs::AbstractVector{<:Pair})
    return FusedGradedOneTo(
        map(p -> to_sector(first(p)), xs),
        Int[last(p) for p in xs],
        false
    )
end

# ========================  conversions between graded-axis types  ========================

FusedGradedOneTo(g::AbstractGradedOneTo{S}) where {S <: Sector} = FusedGradedOneTo{S}(g)
function FusedGradedOneTo{S}(g::AbstractGradedOneTo) where {S <: Sector}
    return FusedGradedOneTo{S, tensorkit_sectortype(S)}(g)
end
FusedGradedOneTo{S, I}(g::FusedGradedOneTo{S, I}) where {S <: Sector, I <: TKS.Sector} = g
# Rejects unsorted or repeated sectors rather than re-sorting. Use `fusesectors` to merge them.
function FusedGradedOneTo{S, I}(g::AbstractGradedOneTo) where {S <: Sector, I <: TKS.Sector}
    return FusedGradedOneTo{S, I}(sectors(g), datalengths(g), isdual(g))
end
Base.convert(::Type{T}, g::AbstractGradedOneTo) where {T <: FusedGradedOneTo} = T(g)

# ========================  fusesectors  ========================

fusesectors(g::FusedGradedOneTo) = g

# Sort the sectors and sum the data lengths of repeated sectors.
function sortmergesectors(
        sectors::AbstractVector{S}, datalengths::AbstractVector{Int}, isdual::Bool
    ) where {S <: Sector}
    merged_sectors = S[]
    merged_datalengths = Int[]
    for p in sortperm(sectors)
        if !isempty(merged_sectors) && isequal(last(merged_sectors), sectors[p])
            merged_datalengths[end] += datalengths[p]
        else
            push!(merged_sectors, sectors[p])
            push!(merged_datalengths, datalengths[p])
        end
    end
    return FusedGradedOneTo(merged_sectors, merged_datalengths, isdual)
end
