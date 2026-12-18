using GradedArrays: SU2, U1, dual, fZ2
using Mooncake: Mooncake
using StableRNGs: StableRNG
using TensorAlgebra: MatricizeContract, bipermutedimsconjadd!, bipermutedimsop,
    bipermutedimsopadd!, contract, contractalign, contractpermconjadd!, contractpermopadd!,
    contractpermopalign, scale!
using Test: @testset

include("mooncakeext_setup.jl")

# A fermionic permutation picks up signs, so the fermionic sector runs every permutation, which
# move legs between the codomain and the domain in different ways.
@testset "MooncakeExt permutation ($sector, op=$op, perm=$perm)" for (
        sector,
        op,
        perm,
    ) in (
        (U1, conj, ((3, 1), (2,))),
        (SU2, conj, ((3, 1), (2,))),
        (fZ2, conj, ((3, 1), (2,))),
        (fZ2, identity, ((3, 1), (2,))),
        (fZ2, identity, ((3,), (1, 2))),
        (fZ2, identity, ((), (3, 2, 1))),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = nothing
    elt = ComplexF64
    α = elt(0.7)
    β = elt(1.3)
    src = randn(rng, elt, (g, dual(g)), (g,))
    dest = bipermutedimsop(op, src, perm...)
    Mooncake.TestUtils.test_rule(
        rng, bipermutedimsopadd!, dest, op, src, perm..., α, β; mode, is_primitive = true
    )
end

@testset "MooncakeExt permutation ($sector, eltype=$elt)" for (sector, elt) in (
        (fZ2, ComplexF64),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = nothing
    α = elt(0.7)
    β = elt(1.3)
    src = randn(rng, elt, (g, dual(g)), (g,))
    # The `Bool` form forwards to the rule of the `op` form, so checking one case is enough.
    @testset "bipermutedimsconjadd!" begin
        dest = bipermutedimsop(conj, src, (3, 1), (2,))
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsconjadd!, dest, true, src, (3, 1), (2,), α, β;
            mode, is_primitive = true
        )
    end
    @testset "real source" begin
        src_real = randn(rng, real(elt), (g, dual(g)), (g,))
        dest = randn_like(rng, complex(elt), bipermutedimsop(conj, src, (3, 1), (2,)))
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, conj, src_real, (3, 1), (2,), complex(α),
            real(β);
            mode, is_primitive = true
        )
    end
end

# `a1[i, j, k] a2[k, j, l] -> a_dest[l, i]`. The fermionic contraction twist depends on the arrows
# of the legs and on conjugation, so the fermionic sector runs every conjugation of the factors.
# The contracted legs `j` and `k` of `a1` point in opposite directions, and so do those of `a2`,
# so each case twists some contracted legs and not others, and a conjugated `a1` also twists its
# open leg.
@testset "MooncakeExt contraction ($sector, op1=$op1, op2=$op2, split=$split)" for (
        sector, op1, op2, (ncodomain1, split),
    ) in (
        (U1, conj, identity, (1, ((2,), (1,)))),
        (SU2, conj, identity, (1, ((2,), (1,)))),
        (fZ2, identity, identity, (1, ((2,), (1,)))),
        (fZ2, conj, identity, (1, ((2,), (1,)))),
        (fZ2, identity, conj, (1, ((2,), (1,)))),
        (fZ2, conj, conj, (1, ((2,), (1,)))),
        (fZ2, identity, identity, (2, ((), (1, 2)))),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = nothing
    elt = ComplexF64
    α = elt(0.7)
    β = elt(1.3)
    arrows = (g, dual(g), g)
    a1 = randn(rng, elt, arrows[1:ncodomain1], map(dual, arrows[(ncodomain1 + 1):end]))
    # The contracted legs of `op2.(a2)` are dual to those of `op1.(a1)`, and `conj` dualizes.
    axes2 = map((dual(op1(axes(a1, 3))), dual(op1(axes(a1, 2))), g)) do ax
        return op2 === conj ? dual(ax) : ax
    end
    a2 = randn(rng, elt, axes2[1:1], map(dual, axes2[2:3]))
    a_dest = contractpermopalign(split..., op1, a1, (1,), (3, 2), op2, a2, (1, 2), (3,))
    Mooncake.TestUtils.test_rule(
        rng, contractpermopadd!, MatricizeContract(), a_dest, split...,
        op1, a1, (1,), (3, 2), op2, a2, (1, 2), (3,), α, β;
        mode, is_primitive = true
    )
    # The `Bool` form forwards to the rule of the `op` form, so checking one case is enough.
    if sector === fZ2 && op1 === conj && op2 === identity
        Mooncake.TestUtils.test_rule(
            rng, contractpermconjadd!, MatricizeContract(), a_dest, split...,
            true, a1, (1,), (3, 2), false, a2, (1, 2), (3,), α, β;
            mode, is_primitive = true
        )
    end
end

@testset "MooncakeExt contraction, real and complex ($sector)" for sector in (fZ2,)
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = nothing
    a1 = randn(rng, Float64, (g,), (g, g))
    a2 = randn(rng, ComplexF64, (g, g), (g,))
    Mooncake.TestUtils.test_rule(
        rng, contract, a1, (:i, :j, :k), a2, (:k, :j, :l); mode, is_primitive = false
    )
end

@testset "MooncakeExt contraction with labels ($sector)" for sector in (SU2,)
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = nothing
    a1 = randn(rng, ComplexF64, (g,), (g, g))
    a2 = randn(rng, ComplexF64, (g, g), (g,))
    Mooncake.TestUtils.test_rule(
        rng, contractalign, (:l, :i), a1, (:i, :j, :k), a2, (:k, :j, :l);
        mode, is_primitive = false
    )
end

# Without a rule, the cotangent of `β` would miss the quantum dimensions, so this uses `SU2`.
@testset "MooncakeExt scale! (β::$(typeof(β)))" for β in (0.7 + 0.2im, 0.7, 2)
    rng = StableRNG(1234)
    g = test_gradedrange(SU2)
    mode = nothing
    a = randn(rng, ComplexF64, (g,), (g,))
    Mooncake.TestUtils.test_rule(rng, scale!, a, β; mode, is_primitive = true)
    m = TensorAlgebra.matricize(a)
    Mooncake.TestUtils.test_rule(rng, scale!, m, β; mode, is_primitive = true)
end
