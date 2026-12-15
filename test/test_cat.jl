using Adapt: adapt
using GradedArrays:
    GradedArray, SU2, U1, dual, fZ2, gradedrange, isdual, mortar_axis, sectors
using TensorAlgebra:
    TensorAlgebra, cat_axes, cat_similar, cat_style, conjed, matricize, permuteddims
using Test: @test, @test_throws, @testset

include("setup.jl")

# Concatenation produces a block-appended (mortar) result axis, in which a sector can repeat: an
# unfused axis. The `GradedArray` carries that axis and scatters the arguments into its fused-sorted
# backing, for abelian and non-abelian symmetries alike.

@testset "cat / directsum" begin
    g1 = gradedrange([U1(0) => 2, U1(1) => 3])
    g2 = gradedrange([U1(0) => 1, U1(1) => 2])

    @testset "cat_axis is concat-order" begin
        # Block-append preserving sector order: sectors of g1 then g2, not merged or sorted.
        ax = TensorAlgebra.cat_axis(g1, g2)
        @test ax == mortar_axis([g1, g2])
        @test sectors(ax) == [U1(0), U1(1), U1(0), U1(1)]
        @test length(ax) == length(g1) + length(g2)
        # n-ary folds pairwise, staying concat-order.
        @test TensorAlgebra.cat_axis(g1, g2, g1) == mortar_axis([g1, g2, g1])
    end

    @testset "cat_axis duality" begin
        @test isdual(TensorAlgebra.cat_axis(dual(g1), dual(g2)))
        @test !isdual(TensorAlgebra.cat_axis(g1, g2))
        # Mismatched arrows cannot be concatenated.
        @test_throws ArgumentError TensorAlgebra.cat_axis(dual(g1), g2)
    end

    @testset "cat_axes" begin
        a1 = randn(g1, g1)
        a2 = randn(g2, g2)
        @test cat_axes(Val((1, 2)), a1, a2) ==
            (mortar_axis([g1, g2]), mortar_axis([g1, g2]))
    end

    @testset "cat_similar allocates a graded array with concat axes" begin
        a1 = randn(g1, g1)
        a2 = randn(g2, g2)
        ax = cat_axes(Val((1, 2)), a1, a2)
        d = cat_similar(cat_style(Val((1, 2)), a1, a2), Float64, ax, a1, a2)
        @test d isa GradedArray
        @test eltype(d) == Float64
        @test axes(d) == (mortar_axis([g1, g2]), mortar_axis([g1, g2]))
    end

    # `ondev_equal` checks that the result keeps the operands' buffer type and matches the host
    # result. A dense array does not carry fermion signs, so fZ2 results compare graded buffers.
    function ondev_equal(r, r_host, arrayt)
        return matricize(r).buffer isa arrayt &&
            matricize(adapt(Array, r)).buffer == matricize(r_host).buffer
    end
    gf = gradedrange([fZ2(false) => 2, fZ2(true) => 1])

    @testset "cat data placement (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a1 = randn(g1, g1)
        a2 = randn(g2, g2)
        r = TensorAlgebra.concatenate((1, 2), dev(a1), dev(a2))
        @test matricize(r).buffer isa arrayt
        @test axes(r) == (mortar_axis([g1, g2]), mortar_axis([g1, g2]))
        @test Array(adapt(Array, r)) == cat(Array(a1), Array(a2); dims = (1, 2))

        b1 = randn(g1, g1)
        b2 = randn(g2, g1)
        r = TensorAlgebra.concatenate(1, dev(b1), dev(b2))
        @test matricize(r).buffer isa arrayt
        @test axes(r) == (mortar_axis([g1, g2]), g1)
        @test Array(adapt(Array, r)) == cat(Array(b1), Array(b2); dims = 1)
    end

    @testset "directsum defaults to cat (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        a1 = randn(g1, g1)
        a2 = randn(g2, g2)
        r = TensorAlgebra.directsum((1, 2), dev(a1), dev(a2))
        @test matricize(r).buffer isa arrayt
        @test Array(adapt(Array, r)) == cat(Array(a1), Array(a2); dims = (1, 2))

        b1 = randn((gf, gf), (gf,))
        b2 = randn((gf, gf), (gf,))
        @test ondev_equal(
            TensorAlgebra.directsum((1, 2, 3), dev(b1), dev(b2)),
            TensorAlgebra.directsum((1, 2, 3), b1, b2), arrayt
        )
    end

    gs1 = gradedrange([SU2(0) => 2, SU2(1 // 2) => 1, SU2(1) => 1])
    gs2 = gradedrange([SU2(1 // 2) => 2, SU2(0) => 1])
    @testset "non-abelian cat (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        for dims in ((1,), (2,), (3,), (1, 3), (1, 2, 3))
            # Only the concatenated axes differ between the arguments.
            g(d) = d in dims ? gs2 : gs1
            a1 = randn((gs1, dual(gs1)), (gs1,))
            a2 = randn((g(1), dual(g(2))), (g(3),))
            r = cat(dev(a1), dev(a2); dims)
            @test matricize(r).buffer isa arrayt
            @test axes(r) == ntuple(
                d -> d in dims ? mortar_axis([axes(a1, d), axes(a2, d)]) : axes(a1, d),
                3
            )
            @test Array(adapt(Array, r)) ≈ cat(Array(a1), Array(a2); dims)
        end

        # Arguments with different codomain/domain splits, and promotion of the element type.
        a1 = randn((gs1, gs1), (gs1,))
        a2 = randn(ComplexF64, (gs2, gs1, dual(gs1)), ())
        r = TensorAlgebra.concatenate((1,), dev(a1), dev(a2))
        @test eltype(r) == ComplexF64
        @test matricize(r).buffer isa arrayt
        @test Array(adapt(Array, r)) ≈ cat(Array(a1), Array(a2); dims = 1)

        a3 = randn((gs2, gs2), (gs1,))
        @test_throws DimensionMismatch cat(dev(a1), dev(a3); dims = 1)
    end

    @testset "concatenatepermconj (arraytype=$arrayt)" for arrayt in arraytypes
        dev = adapt(arrayt)
        for (g1, g2) in ((gs1, gs2), (gf, gf))
            a = randn((g1, dual(g1)), (g1,))
            b = randn(ComplexF64, (g2, dual(g1)), (g1,))
            # `b` stored conjugated, permuted, and with a different split. Undoing that while
            # concatenating gives the same result as concatenating `b` itself.
            b_stored = TensorAlgebra.bipermutedimsconj(true, b, (3,), (1, 2))
            perm = (2, 3, 1)
            r_ref = TensorAlgebra.concatenate(1, a, b)
            r = TensorAlgebra.concatenatepermconj(
                1, false, dev(a), (1, 2, 3), true, dev(b_stored), perm
            )
            @test matricize(r).buffer isa arrayt
            @test axes(r) == axes(r_ref)
            @test adapt(Array, r) ≈ r_ref
            r = TensorAlgebra.concatenatepermop(
                1, identity, dev(a), (1, 2, 3), conj, dev(b_stored), perm
            )
            @test adapt(Array, r) ≈ r_ref
            # Lazily conjugated and permuted inputs take the same path.
            b_lazy = conjed(permuteddims(dev(b_stored), perm))
            @test adapt(Array, TensorAlgebra.concatenate(1, dev(a), b_lazy)) ≈ r_ref
            # Invalid inputs are rejected before anything is copied.
            dest = similar(dev(r_ref))
            @test_throws ArgumentError TensorAlgebra.concatenatepermconj!(
                dest, 1, false, dev(a)
            )
            # Concatenated along leg 2, leg 1 of `a` doesn't match the destination's.
            @test_throws DimensionMismatch TensorAlgebra.concatenatepermconj!(
                dest, 2, false, dev(a), (1, 2, 3), false, dev(b), (1, 2, 3)
            )
        end
    end

    @testset "Base.cat routes through concatenate (arraytype=$arrayt)" for arrayt in
        arraytypes

        dev = adapt(arrayt)
        a1 = randn(g1, g1)
        a2 = randn(g2, g2)
        r = cat(dev(a1), dev(a2); dims = (1, 2))
        @test matricize(r).buffer isa arrayt
        @test Array(adapt(Array, r)) == cat(Array(a1), Array(a2); dims = (1, 2))
        a3 = randn(g1, g2)
        @test ondev_equal(cat(dev(a1), dev(a3); dims = 2), cat(a1, a3; dims = 2), arrayt)

        b1 = randn((gf, gf), (gf,))
        b2 = randn((gf, gf), (gf,))
        for dims in (1, 3)
            @test ondev_equal(cat(dev(b1), dev(b2); dims), cat(b1, b2; dims), arrayt)
        end
    end
end
