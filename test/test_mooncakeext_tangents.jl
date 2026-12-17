using GradedArrays: SU2, U1, dual, fZ2
using LinearAlgebra: norm
using Mooncake: Mooncake
using StableRNGs: StableRNG
using TensorAlgebra: TensorAlgebra, svd_compact
using Test: @test, @testset

include("mooncakeext_setup.jl")

@testset "MooncakeExt tangent types" begin
    g = test_gradedrange(U1)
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

@testset "MooncakeExt tangent interface ($sector, eltype=$elt)" for (sector, elt) in (
        (SU2, ComplexF64),
    )
    rng = StableRNG(1234)
    g = test_gradedrange(sector)
    a = randn(rng, elt, (g, g), (g,))
    m = TensorAlgebra.matricize(a)
    s = svd_compact(a, (1, 2), (3,))[2]
    @testset "$(nameof(typeof(x)))" for x in (a, m, s, s.diag)
        Mooncake.TestUtils.test_data(rng, x)
        # `test_data` checks the rules of field access and construction in reverse mode only.
        @testset "forward $f" for f in (getfield, Mooncake.lgetfield, Mooncake._new_)
            for args in Mooncake.TestUtils.generate_args(f, x)
                Mooncake.TestUtils.test_rule(
                    rng, f, args...;
                    mode = Mooncake.ForwardMode, interface_only = true, perf_flag = :none
                )
            end
        end
    end
end
