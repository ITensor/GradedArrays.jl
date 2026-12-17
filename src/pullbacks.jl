# ========================  contraction pullback  ========================
# With fermionic sectors the cotangent of one factor of a contraction is the contraction of the
# output cotangent with the other factor twisted on its contracted non-dual legs and its open dual
# legs (after conjugation), as in TensorKit's `blas_contract_pullback_ΔA!`. The twist goes on a
# copy.
function cotangent_twisted(isconj::Bool, a::GradedArray, perm_contracted, perm_open)
    TKS.BraidingStyle(sectortype(a)) isa TKS.Fermionic || return a
    dims = (
        filter(i -> !(isdual(axes(a, i)) ⊻ isconj), perm_contracted)...,
        filter(i -> isdual(axes(a, i)) ⊻ isconj, perm_open)...,
    )
    isempty(dims) && return a
    return twist!(copy(a), dims)
end

# A `DiagonalGradedArray`, such as the singular values of `svd_compact`, can't hold a general
# cotangent, so the pullbacks accumulate into a full array and project it onto the diagonal
# afterwards.
fullcotangent(Δa) = Δa
function fullcotangent(Δa::DiagonalGradedArray)
    return zero!(TA.similar_map(Δa, eltype(Δa), axes_codomain(Δa), axes_domain(Δa)))
end

function TA.contractpermconjadd_pullback!(
        algorithm::TA.ContractAlgorithm,
        Δa_dest, Δa1, Δa2, a_dest::GradedArray, perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1::GradedArray, perm1_codomain, perm1_domain,
        isconj2::Bool, a2::GradedArray, perm2_codomain, perm2_domain, α::Number, β::Number
    )
    # Taken from the untwisted factors, before the generic pullback overwrites `Δa_dest`.
    Δα = if α isa Union{Integer, Complex{<:Integer}}
        nothing
    else
        Δα′ = dot(
            TA.contractpermconjalign(
                perm_dest_codomain, perm_dest_domain,
                isconj1, a1, perm1_codomain, perm1_domain,
                isconj2, a2, perm2_codomain, perm2_domain
            ),
            Δa_dest
        )
        α isa Real ? oftype(α, real(Δα′)) : oftype(α, Δα′)
    end
    Δa1_full = fullcotangent(Δa1)
    Δa2_full = fullcotangent(Δa2)
    # The cotangent of each factor involves only the other factor, so both are twisted at once.
    a1′ = cotangent_twisted(isconj1, a1, perm1_domain, perm1_codomain)
    a2′ = cotangent_twisted(isconj2, a2, perm2_codomain, perm2_domain)
    _, _, _, _, Δβ = @invoke TA.contractpermconjadd_pullback!(
        algorithm::TA.ContractAlgorithm, Δa_dest, Δa1_full, Δa2_full, a_dest::Any,
        perm_dest_codomain, perm_dest_domain,
        isconj1::Bool, a1′::Any, perm1_codomain, perm1_domain,
        isconj2::Bool, a2′::Any, perm2_codomain, perm2_domain, α::Number, β::Number
    )
    Δa1_full === Δa1 || TA.add!(Δa1, TA.projectto!(similar(Δa1), Δa1_full))
    Δa2_full === Δa2 || TA.add!(Δa2, TA.projectto!(similar(Δa2), Δa2_full))
    return Δa_dest, Δa1, Δa2, Δα, Δβ
end

# ========================  permutation pullback  ========================
function TA.bipermutedimsconjadd_pullback!(
        Δdest, Δsrc::DiagonalGradedArray, dest, isconj::Bool, src,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    Δsrc_full = fullcotangent(Δsrc)
    _, _, Δα, Δβ = @invoke TA.bipermutedimsconjadd_pullback!(
        Δdest, Δsrc_full::Any, dest, isconj::Bool, src,
        perm_codomain, perm_domain, α::Number, β::Number
    )
    TA.add!(Δsrc, TA.projectto!(similar(Δsrc), Δsrc_full))
    return Δdest, Δsrc, Δα, Δβ
end

# ========================  factorization pullbacks  ========================
# MatrixAlgebraKit's pullbacks on the fused matrices run TensorKit's, which apply the dense
# pullbacks block by block, on `TensorMap`s that share storage with the fused matrices so the
# cotangent is written in place.

for pullback! in (
        :qr_pullback!, :lq_pullback!, :left_polar_pullback!, :right_polar_pullback!,
        :svd_trunc_pullback!, :eig_trunc_pullback!, :eigh_trunc_pullback!,
    )
    @eval function MAK.$pullback!(ΔA::FusedGradedMatrix, A, F, ΔF; kwargs...)
        MAK.$pullback!(
            to_tensormap(ΔA), to_tensormap(A), map(to_tensormap, F),
            map(Δ -> isnothing(Δ) ? Δ : to_tensormap(Δ), ΔF);
            kwargs...
        )
        return ΔA
    end
end
for pullback! in (:qr_null_pullback!, :lq_null_pullback!)
    @eval function MAK.$pullback!(ΔA::FusedGradedMatrix, A, N, ΔN; kwargs...)
        MAK.$pullback!(
            to_tensormap(ΔA), to_tensormap(A), to_tensormap(N), to_tensormap(ΔN); kwargs...
        )
        return ΔA
    end
end
# `inds` holds the kept values of each block, in the order of the sectors of the bond axis, while
# TensorKit takes them by sector.
for pullback! in (:svd_pullback!, :eig_pullback!, :eigh_pullback!)
    @eval function MAK.$pullback!(
            ΔA::FusedGradedMatrix, A, F, ΔF, inds = Colon(); kwargs...
        )
        inds_tensorkit = if inds isa Colon
            inds
        else
            Dict(zip(tensorkit_sectors(axis_domain(first(F))), inds))
        end
        MAK.$pullback!(
            to_tensormap(ΔA), to_tensormap(A), map(to_tensormap, F),
            map(Δ -> isnothing(Δ) ? Δ : to_tensormap(Δ), ΔF),
            inds_tensorkit; kwargs...
        )
        return ΔA
    end
end
