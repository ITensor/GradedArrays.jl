using GradedArrays: GradedArray, SU2, U1, dual, fZ2, gradedrange, isdual, sectortype
using LinearAlgebra: dot, norm
using MatrixAlgebraKit: truncrank
using Mooncake: Mooncake
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, MatricizeContract, bipermutedims, bipermutedimsconjadd!,
    bipermutedimsop, bipermutedimsopadd!, contract, contractalign, contractpermconjadd!,
    contractpermopadd!, contractpermopalign, eigh_full, left_polar, qr_compact, svd_compact,
    svd_trunc
using Test: @test, @testset

# Mooncake can't differentiate through `JLArray` (its tangent type is not an array), so these
# tests use `Array` storage only.

const mode = Mooncake.ReverseMode
const graded_axes = (
    gradedrange([U1(0) => 1, U1(1) => 2, U1(-1) => 1]),
    gradedrange([fZ2(false) => 2, fZ2(true) => 1]),
)
# The non-abelian case runs only with `Float64` and skips the factorizations, to keep the
# test time down.
const linear_cases = (
    Iterators.product(graded_axes, (Float64, ComplexF64))...,
    (gradedrange([SU2(0) => 2, SU2(1 // 2) => 1]), Float64),
)

# A random array with the axes of `a` and the same codomain/domain split.
function randn_like(rng, elt::Type, a::GradedArray)
    nc = TensorAlgebra.ndims_codomain(a)
    return randn(rng, elt, axes(a)[1:nc], map(dual, axes(a)[(nc + 1):end]))
end
randn_like(rng, a::GradedArray) = randn_like(rng, eltype(a), a)

@testset "MooncakeExt tangent types" begin
    g = first(graded_axes)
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

# `test_data` also runs inference and allocation checks through JET and AllocCheck, which can't
# be test dependencies: JET needs a newer JuliaSyntax than the formatter in the docs environment
# of this workspace. Mooncake's `test_hook` lets a test suite skip those checks.
for f in (
        Mooncake.TestUtils.test_opt, Mooncake.TestUtils.report_opt,
        Mooncake.TestUtils.check_allocs,
    )
    @eval Mooncake.TestUtils.test_hook(_, ::typeof($f), args...; kws...) = nothing
end

@testset "MooncakeExt tangent interface ($(sectortype(g)), eltype=$elt)" for (g, elt) in (
        (first(graded_axes), Float64),
        (gradedrange([SU2(0) => 2, SU2(1 // 2) => 1]), ComplexF64),
    )
    rng = StableRNG(1234)
    a = randn(rng, elt, (g, g), (g,))
    m = TensorAlgebra.matricize(a)
    s = svd_compact(a, (1, 2), (3,))[2]
    @testset "$(nameof(typeof(x)))" for x in (a, m, s, s.diag)
        Mooncake.TestUtils.test_data(rng, x)
    end
end

@testset "MooncakeExt permutation ($(sectortype(g)), eltype=$elt)" for (g, elt) in
    linear_cases

    rng = StableRNG(1234)
    α = elt(0.7)
    β = elt(1.3)
    src = randn(rng, elt, (g, dual(g)), (g,))
    @testset "op=$op, perm=$perm" for op in (identity, conj),
            perm in (((3, 1), (2,)), ((3,), (1, 2)), ((), (3, 2, 1)))

        dest = bipermutedimsop(op, src, perm...)
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsopadd!, dest, op, src, perm..., α, β;
            mode, is_primitive = true
        )
        Mooncake.TestUtils.test_rule(
            rng, bipermutedimsconjadd!, dest, op === conj, src, perm..., α, β;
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

@testset "MooncakeExt contraction ($(sectortype(g)), eltype=$elt)" for (g, elt) in
    linear_cases

    rng = StableRNG(1234)
    α = elt(0.7)
    β = elt(1.3)
    # `a1[i, j, k] a2[k, j, l] -> a_dest[l, i]`, with the arrows on the contracted legs `j` and
    # `k` out, mixed or in, since the fermionic contraction twist depends on them.
    @testset "op1=$op1, op2=$op2, arrows=$(map(isdual, arrows)), split=$split" for (
                op1,
                op2,
            ) in (
                (identity, identity), (conj, identity), (identity, conj), (conj, conj),
            ),
            arrows in ((g, g, g), (g, dual(g), g), (g, dual(g), dual(g))),
            (ncodomain1, split) in ((1, ((2,), (1,))), (2, ((), (1, 2))))

        a1 = randn(
            rng, elt, arrows[1:ncodomain1], map(dual, arrows[(ncodomain1 + 1):end])
        )
        # The contracted legs of `op2.(a2)` are dual to those of `op1.(a1)`, and `conj` dualizes.
        axes2 = map((dual(op1(axes(a1, 3))), dual(op1(axes(a1, 2))), g)) do ax
            return op2 === conj ? dual(ax) : ax
        end
        a2 = randn(rng, elt, axes2[1:1], map(dual, axes2[2:3]))
        a_dest = contractpermopalign(
            split..., op1, a1, (1,), (3, 2), op2, a2, (1, 2), (3,)
        )
        Mooncake.TestUtils.test_rule(
            rng, contractpermopadd!, MatricizeContract(), a_dest, split...,
            op1, a1, (1,), (3, 2), op2, a2, (1, 2), (3,), α, β;
            mode, is_primitive = true
        )
        # The `Bool` form forwards to the rule of the `op` form, so checking one case is enough.
        if arrows == (g, g, g) && ncodomain1 == 1
            Mooncake.TestUtils.test_rule(
                rng, contractpermconjadd!, MatricizeContract(), a_dest, split...,
                op1 === conj, a1, (1,), (3, 2), op2 === conj, a2, (1, 2), (3,), α, β;
                mode, is_primitive = true
            )
        end
    end
    @testset "real and complex" begin
        a1 = randn(rng, real(elt), (g,), (g, g))
        a2 = randn(rng, complex(elt), (g, g), (g,))
        Mooncake.TestUtils.test_rule(
            rng, contract, a1, (:i, :j, :k), a2, (:k, :j, :l); mode, is_primitive = false
        )
    end
    @testset "contract with labels" begin
        a1 = randn(rng, elt, (g,), (g, g))
        a2 = randn(rng, elt, (g, g), (g,))
        Mooncake.TestUtils.test_rule(
            rng, contractalign, (:l, :i), a1, (:i, :j, :k), a2, (:k, :j, :l);
            mode, is_primitive = false
        )
    end
end

# The losses only depend on gauge-invariant quantities: the spectrum and the reconstructed input
# or projectors.
const labels_a = (:a, :b, :c, :d)

function svd_loss(a, w)
    u, s, vᴴ = svd_compact(a, labels_a, (:c, :a), (:d, :b))
    us = contractalign((:c, :a, :r′), u, (:c, :a, :r), s, (:r, :r′))
    usvᴴ = contractalign(labels_a, us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
    return norm(s)^3 + real(dot(w, usvᴴ))
end
function svd_trunc_loss(a, w)
    u, s, vᴴ, ϵ = svd_trunc(a, labels_a, (:c, :a), (:d, :b); trunc = truncrank(5))
    us = contractalign((:c, :a, :r′), u, (:c, :a, :r), s, (:r, :r′))
    usvᴴ = contractalign(labels_a, us, (:c, :a, :r′), vᴴ, (:r′, :d, :b))
    return norm(s)^3 + real(dot(w, usvᴴ))
end
# Permuting the singular values as a `GradedArray` gives a dense result, whose cotangent is
# projected back onto the diagonal of `s`.
function svd_permute_loss(a, w)
    s = svd_compact(a, labels_a, (:c, :a), (:d, :b))[2]
    sᵀ = bipermutedims(GradedArray(s), (2,), (1,))
    return real(dot(w, sᵀ)) + norm(sᵀ)^3
end
function qr_loss(a, w, w_projector)
    q, r = qr_compact(a, labels_a, (:c, :a), (:d, :b))
    qr = contractalign(labels_a, q, (:c, :a, :r), r, (:r, :d, :b))
    projector = contractalign((:c, :a, :c′, :a′), q, (:c, :a, :r), conj(q), (:c′, :a′, :r))
    return real(dot(w, qr)) + real(dot(w_projector, projector))
end
function polar_loss(a, w)
    u, p = left_polar(a, labels_a, (:c, :a), (:d, :b))
    return real(dot(w, u)) + norm(p)^2
end
function eigh_loss(b, w)
    h = contractalign((:a, :b, :a′, :b′), b, (:a, :b, :k), conj(b), (:a′, :b′, :k))
    d, v = eigh_full(h, (1, 2), (3, 4))
    vd = contractalign((:a, :b, :r′), v, (:a, :b, :r), d, (:r, :r′))
    vdvᴴ = contractalign((:a, :b, :a′, :b′), vd, (:a, :b, :r′), conj(v), (:a′, :b′, :r′))
    return norm(d)^3 + real(dot(w, vdvᴴ))
end

@testset "MooncakeExt factorizations ($(sectortype(g)), eltype=$elt)" for g in graded_axes,
        elt in (Float64, ComplexF64)

    rng = StableRNG(1234)
    a = randn(rng, elt, (g, g), (g, g))
    w = randn_like(rng, a)
    @testset "svd_compact" begin
        Mooncake.TestUtils.test_rule(rng, svd_loss, a, w; mode, is_primitive = false)
    end
    @testset "svd_trunc" begin
        Mooncake.TestUtils.test_rule(rng, svd_trunc_loss, a, w; mode, is_primitive = false)
    end
    @testset "svd_compact, permuted singular values" begin
        s = svd_compact(a, labels_a, (:c, :a), (:d, :b))[2]
        sᵀ = bipermutedims(GradedArray(s), (2,), (1,))
        Mooncake.TestUtils.test_rule(
            rng, svd_permute_loss, a, randn_like(rng, sᵀ); mode, is_primitive = false
        )
    end
    @testset "qr_compact" begin
        q = first(qr_compact(a, labels_a, (:c, :a), (:d, :b)))
        projector =
            contractalign((:c, :a, :c′, :a′), q, (:c, :a, :r), conj(q), (:c′, :a′, :r))
        Mooncake.TestUtils.test_rule(
            rng, qr_loss, a, w, randn_like(rng, projector); mode, is_primitive = false
        )
    end
    @testset "left_polar" begin
        u = first(left_polar(a, labels_a, (:c, :a), (:d, :b)))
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
