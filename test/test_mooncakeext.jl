using AllocCheck: AllocCheck
using GradedArrays: GradedArray, SU2, U1, dual, fZ2, gradedrange, isdual, sectortype
using JET: JET
using LinearAlgebra: diag, dot, norm, tr
using MatrixAlgebraKit: truncrank
using Mooncake: Mooncake
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, MatricizeContract, bipermutedims, bipermutedimsconjadd!,
    bipermutedimsop, bipermutedimsopadd!, contract, contractalign, contractpermconjadd!,
    contractpermopadd!, contractpermopalign, eigh_full, left_polar, qr_compact, svd_compact,
    svd_trunc
using Test: @test, @test_throws, @testset

# Mooncake can't differentiate through `JLArray` (its tangent type is not an array), so these
# tests use `Array` storage only.

# Each `test_rule` call compiles for its exact argument types, which dominates the test time, so
# each code path is checked for one sector and element type: `U1` for an abelian sector, `SU2` for
# the quantum dimensions in the inner product, and `fZ2` for the fermionic signs.

# A random array with the axes of `a` and the same codomain/domain split.
function randn_like(rng, elt::Type, a::GradedArray)
    nc = TensorAlgebra.ndims_codomain(a)
    return randn(rng, elt, axes(a)[1:nc], map(dual, axes(a)[(nc + 1):end]))
end
randn_like(rng, a::GradedArray) = randn_like(rng, eltype(a), a)

@testset "MooncakeExt tangent types" begin
    g = gradedrange([U1(0) => 1, U1(1) => 2, U1(-1) => 1])
    a = randn(Float64, (g, g), (g,))
    m = TensorAlgebra.matricize(a)
    for x in (g, dual(g), axes(m, 1), U1(1), fZ2(true), m.datalayout)
        @test Mooncake.tangent_type(typeof(x)) ≡ Mooncake.NoTangent
    end
    @test Mooncake.tangent_type(typeof(g.data)) ≡ Mooncake.NoTangent
    @test Mooncake.tangent_type(typeof(axes(m, 1).data)) ≡ Mooncake.NoTangent
    s = svd_compact(a, (1, 2), (3,))[2]
    for x in (a, m, s, s.diag)
        @test Mooncake.tangent_type(typeof(x)) ≡ typeof(x)
        dx = Mooncake.zero_tangent(x)
        @test dx isa typeof(x)
        @test axes(dx) == axes(x)
        @test iszero(norm(dx))
    end
end

@testset "MooncakeExt tangent interface ($(typeof(first(first(sectors)))), eltype=$elt)" for (
        sectors,
        elt,
    ) in (
        ([SU2(0) => 2, SU2(1 // 2) => 1], ComplexF64),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    a = randn(rng, elt, (g, g), (g,))
    m = TensorAlgebra.matricize(a)
    s = svd_compact(a, (1, 2), (3,))[2]
    @testset "$(nameof(typeof(x)))" for x in (a, m, s, s.diag)
        Mooncake.TestUtils.test_data(rng, x)
    end
end

# A fermionic permutation picks up signs, so the fermionic sector runs every permutation, which
# move legs between the codomain and the domain in different ways.
@testset "MooncakeExt permutation ($(typeof(first(first(sectors)))), op=$op, perm=$perm)" for (
        sectors,
        op,
        perm,
    ) in (
        ([U1(0) => 1, U1(1) => 2, U1(-1) => 1], conj, ((3, 1), (2,))),
        ([SU2(0) => 2, SU2(1 // 2) => 1], conj, ((3, 1), (2,))),
        ([fZ2(false) => 2, fZ2(true) => 1], conj, ((3, 1), (2,))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, ((3, 1), (2,))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, ((3,), (1, 2))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, ((), (3, 2, 1))),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    elt = ComplexF64
    α = elt(0.7)
    β = elt(1.3)
    src = randn(rng, elt, (g, dual(g)), (g,))
    dest = bipermutedimsop(op, src, perm...)
    Mooncake.TestUtils.test_rule(
        rng, bipermutedimsopadd!, dest, op, src, perm..., α, β; mode, is_primitive = true
    )
end

@testset "MooncakeExt permutation ($(typeof(first(first(sectors)))), eltype=$elt)" for (
        sectors,
        elt,
    ) in (
        ([fZ2(false) => 2, fZ2(true) => 1], ComplexF64),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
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
@testset "MooncakeExt contraction ($(typeof(first(first(sectors)))), op1=$op1, op2=$op2, split=$split)" for (
        sectors, op1, op2, (ncodomain1, split),
    ) in (
        ([U1(0) => 1, U1(1) => 2, U1(-1) => 1], conj, identity, (1, ((2,), (1,)))),
        ([SU2(0) => 2, SU2(1 // 2) => 1], conj, identity, (1, ((2,), (1,)))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, identity, (1, ((2,), (1,)))),
        ([fZ2(false) => 2, fZ2(true) => 1], conj, identity, (1, ((2,), (1,)))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, conj, (1, ((2,), (1,)))),
        ([fZ2(false) => 2, fZ2(true) => 1], conj, conj, (1, ((2,), (1,)))),
        ([fZ2(false) => 2, fZ2(true) => 1], identity, identity, (2, ((), (1, 2)))),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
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
    if sectortype(g) === fZ2 && op1 === conj && op2 === identity
        Mooncake.TestUtils.test_rule(
            rng, contractpermconjadd!, MatricizeContract(), a_dest, split...,
            true, a1, (1,), (3, 2), false, a2, (1, 2), (3,), α, β;
            mode, is_primitive = true
        )
    end
end

@testset "MooncakeExt contraction, real and complex ($(typeof(first(first(sectors)))))" for sectors in
    (
        [fZ2(false) => 2, fZ2(true) => 1],
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    a1 = randn(rng, Float64, (g,), (g, g))
    a2 = randn(rng, ComplexF64, (g, g), (g,))
    Mooncake.TestUtils.test_rule(
        rng, contract, a1, (:i, :j, :k), a2, (:k, :j, :l); mode, is_primitive = false
    )
end

@testset "MooncakeExt contraction with labels ($(typeof(first(first(sectors)))))" for sectors in
    (
        [SU2(0) => 2, SU2(1 // 2) => 1],
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    a1 = randn(rng, ComplexF64, (g,), (g, g))
    a2 = randn(rng, ComplexF64, (g, g), (g,))
    Mooncake.TestUtils.test_rule(
        rng, contractalign, (:l, :i), a1, (:i, :j, :k), a2, (:k, :j, :l);
        mode, is_primitive = false
    )
end

# The losses only depend on gauge-invariant quantities: the spectrum and the reconstructed input
# or projectors.
function svd_loss(a, w)
    u, s, vᴴ = svd_compact(a, (:a, :b, :c, :d), (:c, :a), (:d, :b))
    us = contractalign((:c, :a, :r′), u, (:c, :a, :r), s, (:r, :r′))
    usvᴴ = contractalign((:a, :b, :c, :d), us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
    return norm(s)^3 + real(dot(w, usvᴴ))
end
function svd_trunc_loss(a, w)
    u, s, vᴴ, ϵ = svd_trunc(a, (:a, :b, :c, :d), (:c, :a), (:d, :b); trunc = truncrank(5))
    us = contractalign((:c, :a, :r′), u, (:c, :a, :r), s, (:r, :r′))
    usvᴴ = contractalign((:a, :b, :c, :d), us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
    return norm(s)^3 + real(dot(w, usvᴴ))
end
# Permuting the singular values as a `GradedArray` gives a dense result, whose cotangent is
# projected back onto the diagonal of `s`.
function svd_permute_loss(a, w)
    s = svd_compact(a, (:a, :b, :c, :d), (:c, :a), (:d, :b))[2]
    sᵀ = bipermutedims(GradedArray(s), (2,), (1,))
    return real(dot(w, sᵀ)) + norm(sᵀ)^3
end
function qr_loss(a, w, w_projector)
    q, r = qr_compact(a, (:a, :b, :c, :d), (:c, :a), (:d, :b))
    qr = contractalign((:a, :b, :c, :d), q, (:c, :a, :r), r, (:r, :d, :b))
    projector = contractalign((:c, :a, :c′, :a′), q, (:c, :a, :r), conj(q), (:c′, :a′, :r))
    return real(dot(w, qr)) + real(dot(w_projector, projector))
end
function polar_loss(a, w)
    u, p = left_polar(a, (:a, :b, :c, :d), (:c, :a), (:d, :b))
    return real(dot(w, u)) + norm(p)^2
end
function eigh_loss(b, w)
    h = contractalign((:a, :b, :a′, :b′), b, (:a, :b, :k), conj(b), (:a′, :b′, :k))
    d, v = eigh_full(h, (1, 2), (3, 4))
    vd = contractalign((:a, :b, :r′), v, (:a, :b, :r), d, (:r, :r′))
    vdvᴴ = contractalign((:a, :b, :a′, :b′), vd, (:a, :b, :r′), conj(v), (:a′, :b′, :r′))
    return norm(d)^3 + real(dot(w, vdvᴴ))
end

# The reductions weigh the blocks by quantum dimensions, which their rules must not count twice,
# so they run for `SU2`. `maximum` and `minimum` need a real element type, and the smallest entry
# of the singular values is a structural zero.
@testset "MooncakeExt reductions ($(typeof(first(first(sectors)))), eltype=$elt)" for (
        sectors,
        elt,
    ) in (
        ([SU2(0) => 2, SU2(1 // 2) => 1], ComplexF64),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    m1 = TensorAlgebra.matricize(randn(rng, elt, (g, g), (g, g)))
    m2 = TensorAlgebra.matricize(randn(rng, elt, (g, g), (g, g)))
    m_real = TensorAlgebra.matricize(randn(rng, real(elt), (g, g), (g, g)))
    s = svd_compact(randn(rng, real(elt), (g, g), (g, g)), (1, 2), (3, 4))[2]
    Mooncake.TestUtils.test_rule(rng, dot, m1, m2; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, dot, s, m1; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, norm, m1, 2; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, tr, m1; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, tr, s; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, sum, m1; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, sum, abs2, m1; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, maximum, m_real; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, minimum, s; mode, is_primitive = true)
    v = diag(s)
    Mooncake.TestUtils.test_rule(rng, sum, abs2, v; mode, is_primitive = true)
    Mooncake.TestUtils.test_rule(rng, maximum, v; mode, is_primitive = true)
end

# Other functions have no rule for non-abelian sectors, and abelian sectors derive them through
# the storage.
@testset "MooncakeExt sum(f, a) ($(typeof(first(first(sectors)))))" for sectors in (
        [U1(0) => 1, U1(1) => 2, U1(-1) => 1],
        [SU2(0) => 2, SU2(1 // 2) => 1],
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    m = TensorAlgebra.matricize(randn(rng, Float64, (g, g), (g, g)))
    f = a -> sum(x -> 2x, a)
    if sectortype(g) === SU2
        @test_throws ArgumentError Mooncake.prepare_gradient_cache(f, m)
    else
        Mooncake.TestUtils.test_rule(rng, f, m; mode, is_primitive = false)
    end
end

# The factorizations run end to end, which compiles through their pullbacks, so they run for one
# sector and element type. The pullbacks act block by block without fermionic signs, so `SU2`,
# whose quantum dimensions enter the inner product, covers them.
@testset "MooncakeExt factorizations ($(typeof(first(first(sectors)))), eltype=$elt)" for (
        sectors,
        elt,
    ) in (
        ([SU2(0) => 2, SU2(1 // 2) => 1], ComplexF64),
    )
    rng = StableRNG(1234)
    g = gradedrange(sectors)
    mode = Mooncake.ReverseMode
    a = randn(rng, elt, (g, g), (g, g))
    w = randn_like(rng, a)
    @testset "svd_compact" begin
        Mooncake.TestUtils.test_rule(rng, svd_loss, a, w; mode, is_primitive = false)
    end
    @testset "svd_trunc" begin
        Mooncake.TestUtils.test_rule(rng, svd_trunc_loss, a, w; mode, is_primitive = false)
    end
    @testset "svd_compact, permuted singular values" begin
        s = svd_compact(a, (:a, :b, :c, :d), (:c, :a), (:d, :b))[2]
        sᵀ = bipermutedims(GradedArray(s), (2,), (1,))
        Mooncake.TestUtils.test_rule(
            rng, svd_permute_loss, a, randn_like(rng, sᵀ); mode, is_primitive = false
        )
    end
    @testset "qr_compact" begin
        q = first(qr_compact(a, (:a, :b, :c, :d), (:c, :a), (:d, :b)))
        projector =
            contractalign((:c, :a, :c′, :a′), q, (:c, :a, :r), conj(q), (:c′, :a′, :r))
        Mooncake.TestUtils.test_rule(
            rng, qr_loss, a, w, randn_like(rng, projector); mode, is_primitive = false
        )
    end
    @testset "left_polar" begin
        u = first(left_polar(a, (:a, :b, :c, :d), (:c, :a), (:d, :b)))
        Mooncake.TestUtils.test_rule(
            rng, polar_loss, a, randn_like(rng, u); mode, is_primitive = false
        )
    end
    @testset "eigh_full" begin
        b = randn(rng, elt, (g, g), (g,))
        w_h = randn(rng, elt, (g, g), (g, g))
        Mooncake.TestUtils.test_rule(rng, eigh_loss, b, w_h; mode, is_primitive = false)
    end
end
