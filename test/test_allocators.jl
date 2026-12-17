import MatrixAlgebraKit as MAK
using Bumper: Bumper
using GradedArrays:
    GradedArrays, FusedGradedDiagonal, FusedGradedMatrix, SU2, U1, dual, fU1, gradedrange
using TensorAlgebra:
    TensorAlgebra, DefaultAllocator, NativeBackend, contract, matricize, temporary_allocator
using TensorOperations: TensorOperations as TO
using Test: @test, @testset

include("setup.jl")

# Counts the dense allocations served from it, and records its checkpoints and resets.
struct CountingAllocator
    nallocs::Base.RefValue{Int}
    log::Vector{Symbol}
end
CountingAllocator() = CountingAllocator(Ref(0), Symbol[])
function TensorAlgebra.similar_map(
        allocator::CountingAllocator, prototype::DenseArray, ::Type{T},
        axes_codomain::Tuple{Vararg{Base.OneTo}}, axes_domain::Tuple{Vararg{Base.OneTo}}
    ) where {T}
    allocator.nallocs[] += 1
    return TensorAlgebra.similar_map(prototype, T, axes_codomain, axes_domain)
end
function TensorAlgebra.allocator_checkpoint!(allocator::CountingAllocator)
    push!(allocator.log, :checkpoint)
    return length(allocator.log)
end
function TensorAlgebra.allocator_reset!(allocator::CountingAllocator, checkpoint)
    push!(allocator.log, :reset)
    return allocator
end
# Graded permutes run on TensorOperations, which can't allocate from this allocator. Its
# default allocator is used there, so only the graded arrays' own storage is counted.
function TensorAlgebra.to_tensoroperations_allocator(::CountingAllocator)
    return TO.DefaultAllocator()
end

@testset "allocators (arraytype=$arrayt, sector=$S)" for arrayt in arraytypes,
        S in (U1, fU1, SU2)

    dev = adapt(arrayt)
    g = if S === SU2
        gradedrange([SU2(0) => 2, SU2(1 // 2) => 1])
    else
        gradedrange([S(0) => 2, S(1) => 3])
    end
    a = dev(randn(g, g, dual(g), dual(g)))
    b = dev(randn(g, g, dual(g), dual(g)))
    labels_a, labels_b = (1, -1, 2, -2), (2, -3, 1, -4)
    c_ref, _ = contract(a, labels_a, b, labels_b)
    a_perm_ref = permutedims(a, (2, 1, 4, 3))

    @testset "native contraction" begin
        # The matricized copies and the product come from the allocator and are released, and
        # the result does not.
        allocator = CountingAllocator()
        c, _ = contract(a, labels_a, b, labels_b; backend = NativeBackend(), allocator)
        @test c ≈ c_ref
        @test allocator.nallocs[] > 0
        @test allocator.log == [:checkpoint, :reset]
        nallocs = allocator.nallocs[]
        c, _ = contract(
            a, labels_a, b, labels_b;
            backend = NativeBackend(), allocator = temporary_allocator(allocator)
        )
        @test c ≈ c_ref
        @test allocator.nallocs[] == 2 * nallocs + 1
    end

    @testset "permute" begin
        allocator = CountingAllocator()
        a_perm = TensorAlgebra.permutedims(a, (2, 1, 4, 3); allocator)
        @test a_perm ≈ a_perm_ref
        @test allocator.nallocs[] == 0
        a_perm = TensorAlgebra.permutedims(
            a, (2, 1, 4, 3); allocator = temporary_allocator(allocator)
        )
        @test a_perm ≈ a_perm_ref
        @test allocator.nallocs[] == 1
    end

    @testset "fused matrices" begin
        m = matricize(a, (1, 2), (3, 4))
        @test m isa FusedGradedMatrix
        # Through `Array`, since the SVD runs on the CPU.
        d = dev(MAK.svd_compact(adapt(Array, m))[2])
        @test d isa FusedGradedDiagonal
        for x in (m, m', d, d')
            allocator = CountingAllocator()
            x_copy = TensorAlgebra.matricizeopcopy(
                identity, x, (1,), (2,); allocator = temporary_allocator(allocator)
            )
            @test x_copy ≈ copy(x)
            @test allocator.nallocs[] == 1
            x_adj = TensorAlgebra.permutedimsconj(
                true, x, (2,), (1,); allocator = temporary_allocator(allocator)
            )
            @test x_adj ≈ copy(x')
            @test allocator.nallocs[] == 2
        end
        for x in (m, d)
            allocator = CountingAllocator()
            y = GradedArrays.allocate_output(*, x, x; allocator)
            @test typeof(y) === typeof(x)
            @test allocator.nallocs[] == 1
        end
    end

    # TensorOperations' allocators and Bumper buffers only serve `Array` storage.
    arrayt === Array || continue

    @testset "Bumper buffer on the native backend" begin
        slab = Bumper.SlabBuffer()
        current = slab.current
        c, _ =
            contract(a, labels_a, b, labels_b; backend = NativeBackend(), allocator = slab)
        @test c ≈ c_ref
        @test slab.current == current
        c, _ = contract(
            a, labels_a, b, labels_b;
            backend = NativeBackend(), allocator = temporary_allocator(slab)
        )
        @test c ≈ c_ref
        @test slab.current > current
    end

    @testset "TensorOperations buffer" begin
        buffer = TO.BufferAllocator()
        c, _ = contract(a, labels_a, b, labels_b; allocator = buffer)
        @test c ≈ c_ref
        @test buffer.offset == 0
        # A result that is itself a temporary lives in the buffer until it is reset, without
        # touching an earlier result.
        c_tmp = TensorAlgebra.checkpoint(buffer) do
            c_tmp, _ = contract(
                a, labels_a, b, labels_b; allocator = temporary_allocator(buffer)
            )
            @test buffer.offset > 0
            return copy(c_tmp)
        end
        @test c_tmp ≈ c_ref
        @test buffer.offset == 0
        @test c ≈ c_ref
    end

    @testset "TensorOperations backends ($backend)" for backend in
        (
            TO.DefaultBackend(),
            TO.StridedBLAS(),
        )
        for allocator in (Bumper.SlabBuffer(), TO.BufferAllocator())
            for allocator in (allocator, temporary_allocator(allocator))
                c, _ = contract(a, labels_a, b, labels_b; backend, allocator)
                @test c ≈ c_ref
                a_perm = TensorAlgebra.permutedims(
                    a, (2, 1, 4, 3); backend, allocator
                )
                @test a_perm ≈ a_perm_ref
            end
        end
    end
end
