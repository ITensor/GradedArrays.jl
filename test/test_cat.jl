using Adapt: adapt
using GradedArrays: GradedArray, U1, dual, fZ2, gradedrange, isdual, mortar_axis, sectors
using TensorAlgebra: TensorAlgebra, cat_axes, cat_similar, cat_style, matricize
using Test: @test, @test_throws, @testset

include("setup.jl")

# Concatenation produces a block-appended (mortar) result axis, in which a sector can repeat: an
# unfused axis. Both backends support this; the fusion backend carries the unfused result axis on the
# `GradedArray` and scatters its blocks into the fused-sorted backing.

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
