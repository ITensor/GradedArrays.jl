using GradedArrays: GradedArray, SU2, U1
using LinearAlgebra: diag, dot, norm, tr
using MatrixAlgebraKit: truncrank
using Mooncake: Mooncake
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, bipermutedims, contractalign, eigh_full, eigh_vals,
    left_polar, qr_compact, svd_compact, svd_trunc, svd_vals
using Test: @test_throws, @testset

include("mooncakeext_setup.jl")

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
svd_vals_loss(a) = sum(svd_vals(a, (:a, :b, :c, :d), (:c, :a), (:d, :b)))
function eigh_vals_loss(b)
    h = contractalign((:a, :b, :a′, :b′), b, (:a, :b, :k), conj(b), (:a′, :b′, :k))
    return minimum(eigh_vals(h, (1, 2), (3, 4)))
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
@testset "MooncakeExt reductions ($sector, eltype=$elt)" for (sector, elt) in (
        (SU2, ComplexF64),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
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

# Other functions have no rule for non-abelian sector, and abelian sector derive them through
# the storage.
@testset "MooncakeExt sum(f, a) ($sector)" for sector in (U1, SU2)
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    mode = Mooncake.ReverseMode
    m = TensorAlgebra.matricize(randn(rng, Float64, (g, g), (g, g)))
    f = a -> sum(x -> 2x, a)
    if sector === SU2
        @test_throws ArgumentError Mooncake.prepare_gradient_cache(f, m)
    else
        Mooncake.TestUtils.test_rule(rng, f, m; mode, is_primitive = false)
    end
end

# The factorizations run end to end, which compiles through their pullbacks, so they run for one
# sector and element type. The pullbacks act block by block without fermionic signs, so `SU2`,
# whose quantum dimensions enter the inner product, covers them.
@testset "MooncakeExt factorizations ($sector, eltype=$elt)" for (sector, elt) in (
        (SU2, ComplexF64),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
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
    @testset "svd_vals" begin
        Mooncake.TestUtils.test_rule(rng, svd_vals_loss, a; mode, is_primitive = false)
    end
    @testset "eigh_vals" begin
        b = randn(rng, elt, (g, g), (g,))
        Mooncake.TestUtils.test_rule(rng, eigh_vals_loss, b; mode, is_primitive = false)
    end
end
