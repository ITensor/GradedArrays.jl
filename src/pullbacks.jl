# ========================  contraction pullback  ========================
# With fermionic sectors the cotangent of one factor of a contraction is the contraction of the
# output cotangent with the other factor twisted on its contracted non-dual legs and its open dual
# legs (after `op`), as in TensorKit's `blas_contract_pullback_ΔA!`. The twist goes on a copy.
function cotangent_twisted(op, a::GradedArray, perm_contracted, perm_open)
    TKS.BraidingStyle(sectortype(a)) isa TKS.Fermionic || return a
    isconj = TA.isopconj(op)
    dims = (
        filter(i -> !(isdual(axes(a, i)) ⊻ isconj), perm_contracted)...,
        filter(i -> isdual(axes(a, i)) ⊻ isconj, perm_open)...,
    )
    isempty(dims) && return a
    return TA.twist!(copy(a), dims)
end

function TA.contractpermopadd_pullback_a1!(
        Δa1, Δa_dest, a_dest::GradedArray, perm_dest_codomain, perm_dest_domain,
        op1, a1::GradedArray, perm1_codomain, perm1_domain,
        op2, a2::GradedArray, perm2_codomain, perm2_domain, α::Number
    )
    a2′ = cotangent_twisted(op2, a2, perm2_codomain, perm2_domain)
    return @invoke TA.contractpermopadd_pullback_a1!(
        Δa1, Δa_dest, a_dest::Any, perm_dest_codomain, perm_dest_domain,
        op1, a1::Any, perm1_codomain, perm1_domain,
        op2, a2′::Any, perm2_codomain, perm2_domain, α::Number
    )
end
function TA.contractpermopadd_pullback_a2!(
        Δa2, Δa_dest, a_dest::GradedArray, perm_dest_codomain, perm_dest_domain,
        op1, a1::GradedArray, perm1_codomain, perm1_domain,
        op2, a2::GradedArray, perm2_codomain, perm2_domain, α::Number
    )
    a1′ = cotangent_twisted(op1, a1, perm1_domain, perm1_codomain)
    return @invoke TA.contractpermopadd_pullback_a2!(
        Δa2, Δa_dest, a_dest::Any, perm_dest_codomain, perm_dest_domain,
        op1, a1′::Any, perm1_codomain, perm1_domain,
        op2, a2::Any, perm2_codomain, perm2_domain, α::Number
    )
end

# ========================  factorization pullbacks  ========================
# MatrixAlgebraKit's pullbacks on the fused matrices run TensorKit's, which apply the dense
# pullbacks block by block, on `TensorMap`s that share storage with the fused matrices so the
# cotangent is written in place.

function to_tensormap(m::AbstractFusedGradedMatrix)
    return to_tensormap(m, axes_codomain(m), axes_domain(m))
end

for pullback! in (
        :qr_pullback!, :lq_pullback!, :left_polar_pullback!, :right_polar_pullback!,
        :svd_trunc_pullback!, :eig_trunc_pullback!, :eigh_trunc_pullback!,
    )
    @eval function MAK.$pullback!(ΔA::FusedGradedMatrix, A, F, ΔF; kwargs...)
        MAK.$pullback!(
            to_tensormap(ΔA), to_tensormap(A), map(to_tensormap, F), map(to_tensormap, ΔF);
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
            to_tensormap(ΔA), to_tensormap(A), map(to_tensormap, F), map(to_tensormap, ΔF),
            inds_tensorkit; kwargs...
        )
        return ΔA
    end
end
