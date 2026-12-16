import GradedArrays
using BlockArrays: Block, blocklengths, blocksize
using GradedArrays: GradedArray, Sector, U1, UniqueSectorArray, UniqueSectorDelta, dual,
    eachblockstoredindex, eachstructureaxis, fZ2, flip, gradedrange, isdual, sectors,
    structureaxes, with_block_indexing, with_scalar_indexing
using LinearAlgebra: Diagonal, dot
using Random: randn!
using TensorAlgebra: TensorAlgebra, DirectPermute, MatricizeContract, contract,
    contractalign, contractpermopadd!, matricize, matricizeop, permutedimsop, project,
    unmatricize, unmatricize!, unmatricizeadd!, unproject
using TensorKitSectors: TensorKitSectors as TKS
using TensorOperations: TensorOperations as TO
using Test: @test, @test_throws, @testset

include("setup.jl")

const fP0 = fZ2(false)  # even parity
const fP1 = fZ2(true)   # odd parity

# `Array(::GradedArray)` matches TensorKit's `convert(Array, ::TensorMap)`: split-dependent, with no
# fermion domain-bend sign baked into the dense entries.

@testset "fermionparity / twist" begin
    # `FermionNumber = U1Irrep ⊠ FermionParity` is a product sector with a bosonic
    # component, on which `TKS.fermionparity` errors; decomposing over components with a
    # bosonic-irrep fallback handles it.
    for n in -2:2
        c = Sector(TKS.FermionNumber(n))
        @test GradedArrays.twist(c) == (isodd(n) ? -1 : 1)
        @test GradedArrays.fermionparity(c) == isodd(n)
    end

    # The same holds when the product is named rather than positional.
    for n in -2:2
        c = Sector(; N = TKS.U1Irrep(n), f = TKS.FermionParity(isodd(n)))
        @test GradedArrays.twist(c) == (isodd(n) ? -1 : 1)
        @test GradedArrays.fermionparity(c) == isodd(n)
    end

    # A product of bosonic sectors, and the empty product, twist trivially.
    boson = Sector(TKS.U1Irrep(1), TKS.SU2Irrep(1))
    @test GradedArrays.twist(boson) == 1
    @test GradedArrays.twist(Sector(())) == 1

    # Plain bosonic group irreps have even fermion parity.
    @test GradedArrays.fermionparity(U1(2)) == false
    @test GradedArrays.fermionparity(U1(0)) == false

    # `FermionParity` delegates to TensorKitSectors unchanged.
    @test GradedArrays.fermionparity(fP0) == false
    @test GradedArrays.fermionparity(fP1) == true

    # A sector with no fermion parity (an anyon) has no method.
    @test_throws MethodError GradedArrays.fermionparity(Sector(TKS.FibonacciAnyon(:τ)))

    # `twist!` is total over array types: a non-graded array has no sectors, so no braiding and no
    # twist. `twist_codomain!` and `twist_domain!` accept any array, and reach dense and `Diagonal`
    # factors.
    a = randn(2, 2)
    @test GradedArrays.twist!(copy(a), (1,)) == a
    d = Diagonal(randn(3))
    @test GradedArrays.twist!(copy(d), (1,)) == d
    @test GradedArrays.twist_codomain!(copy(a), 1) == a
    @test GradedArrays.twist_domain!(copy(a), 1) == a
end

function randn_blockdiagonal(elt::Type, axs::Tuple)
    a = zeros(elt, axs...)
    blockdiaglength = minimum(blocksize(a))
    N = ndims(a)
    with_block_indexing() do
        for i in 1:blockdiaglength
            block_sectors = ntuple(d -> eachstructureaxis(axs[d])[i], N)
            block_dims = ntuple(d -> blocklengths(axs[d])[i], N)
            block_data = randn!(Array{elt}(undef, block_dims...))
            a[Block(ntuple(Returns(i), N)...)] =
                UniqueSectorArray(block_data, block_sectors)
        end
    end
    return a
end

@testset "masked_inversion_parity" begin
    mip = GradedArrays.masked_inversion_parity

    # No odd sectors: no phase regardless of permutation
    @test mip((false, false), (2, 1)) == 1
    @test mip((false, false, false), (3, 2, 1)) == 1

    # Identity permutation: always +1
    @test mip((true, true), (1, 2)) == 1
    @test mip((true, true, true), (1, 2, 3)) == 1

    # One odd, one even: swap gives +1 (no odd-odd pair)
    @test mip((true, false), (2, 1)) == 1
    @test mip((false, true), (2, 1)) == 1

    # Two odd sectors: swap gives -1 (one odd-odd inversion)
    @test mip((true, true), (2, 1)) == -1

    # Three odd sectors
    @test mip((true, true, true), (2, 1, 3)) == -1
    @test mip((true, true, true), (1, 3, 2)) == -1
    @test mip((true, true, true), (2, 3, 1)) == 1
    @test mip((true, true, true), (3, 2, 1)) == -1

    # Two odd, one even: only odd-odd pairs count
    @test mip((true, false, true), (3, 2, 1)) == -1
    @test mip((true, false, true), (1, 2, 3)) == 1
    @test mip((true, false, true), (3, 1, 2)) == -1
end

@testset "fermion_permutation_phase" begin
    fpp = GradedArrays.fermion_permutation_phase

    # Bosonic (U1): always +1 regardless of permutation
    u0 = U1(0)
    u1 = U1(1)
    d_bos = UniqueSectorDelta{Float64}((u0, u1))
    @test fpp(d_bos, (2, 1)) == 1
    @test fpp(d_bos, (1, 2)) == 1

    # Even parity only: always +1
    d_even = UniqueSectorDelta{Float64}((fP0, fP0))
    @test fpp(d_even, (2, 1)) == 1
    @test fpp(d_even, (1, 2)) == 1

    # Two odd sectors: identity = +1, swap = -1
    d_odd = UniqueSectorDelta{Float64}((fP1, fP1))
    @test fpp(d_odd, (1, 2)) == 1
    @test fpp(d_odd, (2, 1)) == -1

    # Mixed even/odd: swap gives +1 (only odd-odd pairs contribute)
    d_mix = UniqueSectorDelta{Float64}((fP0, fP1))
    @test fpp(d_mix, (2, 1)) == 1

    d_mix2 = UniqueSectorDelta{Float64}((fP1, fP0))
    @test fpp(d_mix2, (2, 1)) == 1

    # Three odd sectors
    d3 = UniqueSectorDelta{Float64}((fP1, fP1, fP1))
    @test fpp(d3, (1, 2, 3)) == 1
    @test fpp(d3, (2, 3, 1)) == 1
    @test fpp(d3, (2, 1, 3)) == -1
    @test fpp(d3, (3, 2, 1)) == -1
end

@testset "permutedims on fermionic UniqueSectorArray" begin
    with_scalar_indexing() do
        # Two odd sectors: swap picks up -1 phase
        sa = UniqueSectorArray(fill(3.0, 1, 1), (fP1, fP1))
        sp = permutedims(sa, (2, 1))
        @test sp[1, 1] ≈ -3.0
        @test structureaxes(sp) == (fP1, fP1)

        # Two even sectors: swap gives no phase
        sa_even = UniqueSectorArray(fill(3.0, 1, 1), (fP0, fP0))
        sp_even = permutedims(sa_even, (2, 1))
        @test sp_even[1, 1] ≈ 3.0

        # Mixed (even, odd): swap gives no phase
        sa_mix = UniqueSectorArray(fill(3.0, 1, 1), (fP0, fP1))
        sp_mix = permutedims(sa_mix, (2, 1))
        @test sp_mix[1, 1] ≈ 3.0
        @test structureaxes(sp_mix) == (fP1, fP0)

        # Double permutation recovers original (phase squares to 1)
        @test permutedims(permutedims(sa, (2, 1)), (2, 1))[1, 1] ≈ sa[1, 1]

        # Three-index: cyclic permutation of 3 odd sectors → even crossings → +1
        sa3 = UniqueSectorArray(fill(2.0, 1, 1, 1), (fP1, fP1, fP1))
        @test permutedims(sa3, (2, 3, 1))[1, 1, 1] ≈ 2.0
        @test permutedims(sa3, (3, 2, 1))[1, 1, 1] ≈ -2.0
        @test permutedims(sa3, (2, 1, 3))[1, 1, 1] ≈ -2.0

        # Two odd sectors with non-unit data: verify value propagates
        sa_val = UniqueSectorArray(fill(7.5, 1, 1), (fP1, fP1))
        @test permutedims(sa_val, (2, 1))[1, 1] ≈ -7.5

        # No phase for bosonic (U1) sectors even though same permutation
        u1 = U1(1)
        sa_u1 = UniqueSectorArray(fill(3.0, 1, 1), (u1, u1))
        sp_u1 = permutedims(sa_u1, (2, 1))
        @test sp_u1[1, 1] ≈ 3.0
    end
end

@testset "conj on fermionic UniqueSectorArray" begin
    with_scalar_indexing() do
        # Two odd sectors: reversing 2 odd legs is one odd-odd inversion → -1 phase
        sa = UniqueSectorArray(fill(3.0, 1, 1), (fP1, fP1))
        sc = conj(sa)
        @test sc[1, 1] ≈ -3.0
        @test structureaxes(sc) == (dual(fP1), dual(fP1))

        # Two even sectors: no phase, data just conjugated
        @test conj(UniqueSectorArray(fill(3.0, 1, 1), (fP0, fP0)))[1, 1] ≈ 3.0

        # Mixed (even, odd): single odd leg → no odd-odd inversion → no phase
        sa_mix = UniqueSectorArray(fill(3.0, 1, 1), (fP0, fP1))
        @test conj(sa_mix)[1, 1] ≈ 3.0
        @test structureaxes(conj(sa_mix)) == (dual(fP0), dual(fP1))

        # Three odd sectors: reverse(1,2,3) has 3 odd-odd inversions → odd → -1 phase
        @test conj(UniqueSectorArray(fill(2.0, 1, 1, 1), (fP1, fP1, fP1)))[1, 1, 1] ≈ -2.0

        # Complex data: conjugates the data *and* applies the fermionic phase
        sa_c = UniqueSectorArray(fill(1.0 + 2.0im, 1, 1), (fP1, fP1))
        @test conj(sa_c)[1, 1] ≈ -(1.0 - 2.0im)

        # Involution: conj ∘ conj recovers data and sectors (phase squares to 1)
        @test conj(conj(sa))[1, 1] ≈ sa[1, 1]
        @test structureaxes(conj(conj(sa))) == (fP1, fP1)
        @test conj(conj(sa_c))[1, 1] ≈ sa_c[1, 1]

        # Mutation safety: conj must not scale the parent block in place
        sa_mut = UniqueSectorArray(fill(5.0, 1, 1), (fP1, fP1))
        conj(sa_mut)
        @test sa_mut[1, 1] ≈ 5.0

        # Bosonic (U1) sectors: no fermionic phase, just data conj
        u1 = U1(1)
        @test conj(UniqueSectorArray(fill(1.0 + 2.0im, 1, 1), (u1, u1)))[1, 1] ≈ 1.0 - 2.0im
    end
end

@testset "lazy conj of a fermionic UniqueSectorArray" begin
    # Reversing two odd legs gives a -1 phase, which elementwise `conj` of the data would miss.
    sa = UniqueSectorArray(fill(3.0, 1, 1), (fP1, fP1))
    c = TensorAlgebra.conjed(sa)
    @test sum(c) ≈ sum(conj(sa)) ≈ -3.0
    @test maximum(abs, c) ≈ 3.0
    c = TensorAlgebra.conjed(copy(sa))
    @test fill!(c, 2.0) === c
    @test only(GradedArrays.data(copy(c))) ≈ 2.0
    @test only(GradedArrays.data(parent(c))) ≈ -2.0

    # Bosonic sectors carry no sign, so this reduces the parent directly.
    su = UniqueSectorArray(fill(1.0 + 2.0im, 1, 1), (U1(1), U1(1)))
    c = TensorAlgebra.conjed(su)
    @test sum(c) ≈ sum(conj(su)) ≈ 1.0 - 2.0im
    c = TensorAlgebra.conjed(copy(su))
    @test fill!(c, 2.0im) === c
    @test only(GradedArrays.data(parent(c))) ≈ -2.0im
    for s in (fP1, U1(1))
        sa = UniqueSectorArray(randn(ComplexF64, 2, 2), (s, s))
        sb = UniqueSectorArray(randn(ComplexF64, 2, 2), (s, s))
        c = TensorAlgebra.conjed(sa)
        @test dot(c, conj(sb)) ≈ dot(conj(sa), conj(sb))
        @test dot(conj(sb), c) ≈ dot(conj(sb), conj(sa))
        @test c == conj(sa)
        @test conj(sa) == c
        @test c != conj(sb)
        m = map(abs2, c)
        @test m == map(abs2, conj(sa))
        @test axes(m) == axes(conj(sa))
        @test map(x -> 2x, c) == 2 * conj(sa)
    end
end

@testset "lazy conj of a graded array ($kind, arraytype=$arrayt)" for (kind, g) in (
            (:fermionic, gradedrange([fP0 => 2, fP1 => 3])),
            (:bosonic, gradedrange([U1(0) => 2, U1(1) => 3])),
        ),
        arrayt in arraytypes

    dev = adapt(arrayt)
    a = dev(randn_blockdiagonal(ComplexF64, (g, dual(g))))
    b = dev(randn_blockdiagonal(ComplexF64, (g, dual(g))))
    c = TensorAlgebra.conjed(a)
    @test dot(c, conj(b)) ≈ dot(conj(a), conj(b))
    @test dot(conj(b), c) ≈ dot(conj(b), conj(a))
    @test c == conj(a)
    @test conj(a) == c
    @test c != conj(b)
    @test copy(c) == conj(a)
    @test copyto!(similar(conj(a)), c) == conj(a)
    d = TensorAlgebra.conjed(copy(a))
    @test fill!(d, 2.0) === d
    @test copy(d) == fill!(similar(conj(a)), 2.0)
end

# `conj` is routed through `conj.`, so a direct `conj.(a) == conj(a)` check is vacuous. The
# single-operand fermionic sign is pinned by the hand-computed values in the testset above;
# these tests cover what broadcasting adds: composing conj in larger expressions, the graded
# block loop, axis dualization, and the involution.
@testset "conj broadcast composes linearly (sector)" begin
    sa = UniqueSectorArray(fill(1.0 + 2.0im, 1, 1), (fP1, fP1))
    sb = UniqueSectorArray(fill(3.0 - 1.0im, 1, 1), (fP1, fP1))
    cs = conj.(sa) .- conj.(sb) ./ 2
    with_scalar_indexing() do
        @test cs[1, 1] ≈ conj.(sa)[1, 1] - conj.(sb)[1, 1] / 2
    end
    @test structureaxes(cs) == structureaxes(conj.(sa))
end

@testset "conj broadcast on fermionic graded arrays (eltype=$elt)" for elt in
    (Float64, ComplexF64)

    # Mixed even/odd sectors, so the two diagonal blocks pick up different reversal signs.
    g = gradedrange([fP0 => 2, fP1 => 3])
    a = randn_blockdiagonal(elt, (g, dual(g)))
    b = randn_blockdiagonal(elt, (g, dual(g)))

    ca = conj.(a)
    @test ca isa GradedArray
    @test isdual(axes(ca, 1)) == !isdual(axes(a, 1))
    @test isdual(axes(ca, 2)) == !isdual(axes(a, 2))

    # The graded block loop agrees block-by-block with the sector-level conj broadcast.
    with_block_indexing() do
        for I in eachblockstoredindex(a)
            @test ca[I] ≈ conj.(a[I])
        end
    end

    # Involution: the reversal sign squares to 1, recovering the array and its axes.
    @test Array(conj.(ca)) ≈ Array(a)
    @test axes(conj.(ca)) == axes(a)

    # Compound conj broadcasts combine linearly, block by block.
    with_block_indexing() do
        for I in eachblockstoredindex(a)
            @test (conj.(a) .+ conj.(b))[I] ≈ conj.(a[I]) .+ conj.(b[I])
            @test (conj.(a) .- conj.(b) ./ 2)[I] ≈ conj.(a[I]) .- conj.(b[I]) ./ 2
        end
    end

    # Conjugating only one operand leaves dualized axes against non-dual ones: rejected.
    @test_throws DimensionMismatch conj.(a) .- b
end

# A 4-leg all-odd block exercises the multi-leg reversal sign through a broadcast.
@testset "conj broadcast on 4D all-odd graded array (eltype=$elt)" for elt in
    (Float64, ComplexF64)
    r_odd = gradedrange([fP1 => 2])
    a = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
    ca = conj.(a)
    @test all(d -> isdual(axes(ca, d)) == !isdual(axes(a, d)), 1:4)
    with_block_indexing() do
        for I in eachblockstoredindex(a)
            @test ca[I] ≈ conj.(a[I])
        end
    end
    @test Array(conj.(ca)) ≈ Array(a)
end

const elts = (Float32, Float64, Complex{Float32}, Complex{Float64})

# For all-odd blocks, the total phase from permutation + matricize twist is -1,
# so the GradedArray result equals -1 * the dense result.
@testset "contract GradedArray with FermionParity (eltype=$elt)" for elt in
    elts

    r_odd = gradedrange([fP1 => 2])

    @testset "permutedims of all-odd GradedArray picks up -1 phase" begin
        a = randn_blockdiagonal(elt, (r_odd, dual(r_odd)))
        a_perm = permutedims(a, (2, 1))
        a_dense_perm = permutedims(Array(a), (2, 1))
        @test Array(a_perm) ≈ -1 * a_dense_perm
    end

    @testset "conj of all-odd GradedArray picks up -1 phase" begin
        a = randn_blockdiagonal(elt, (r_odd, dual(r_odd)))
        a_dense_before = Array(a)
        ac = conj(a)
        # Every stored block is all-odd → reversal phase -1, on top of data conj.
        @test Array(ac) ≈ -1 * conj(a_dense_before)
        # Axis dualities are flipped.
        @test isdual(axes(ac, 1)) == !isdual(axes(a, 1))
        @test isdual(axes(ac, 2)) == !isdual(axes(a, 2))
        # Involution: conj ∘ conj recovers the original.
        @test Array(conj(ac)) ≈ a_dense_before
        # Mutation safety: conj must not scale the parent's blocks in place.
        @test Array(a) ≈ a_dense_before
    end

    @testset "matrix-matrix contraction" begin
        for r1 in (r_odd, dual(r_odd)),
                r2 in (r_odd, dual(r_odd)),
                r3 in (r_odd, dual(r_odd))

            a1 = randn_blockdiagonal(elt, (r1, dual(r2)))
            a2 = randn_blockdiagonal(elt, (r2, r3))
            a1_dense = Array(a1)
            a2_dense = Array(a2)
            a_dest, labels_dest = contract(a1, (-1, 1), a2, (1, -2))
            a_dest_dense, labels_dest_dense = contract(a1_dense, (-1, 1), a2_dense, (1, -2))
            @test labels_dest == labels_dest_dense
            a_dest_dense = isdual(r2) ? -a_dest_dense : a_dest_dense
            @test Array(a_dest) ≈ a_dest_dense

            # does not depend on input order
            a_dest = permutedims(contract(a2, (1, -2), a1, (-1, 1))[1], (2, 1))
            @test Array(a_dest) ≈ a_dest_dense

            a_dest = contractalign((-1, -2), a2, (1, -2), a1, (-1, 1))
            @test Array(a_dest) ≈ a_dest_dense

            # does not depend on permutations
            a3 = permutedims(a1, (2, 1))
            a_dest, _ = contract(a3, (1, -1), a2, (1, -2))
            @test Array(a_dest) ≈ a_dest_dense

            a4 = permutedims(a2, (2, 1))
            a_dest, _ = contract(a1, (-1, 1), a4, (-2, 1))
            @test Array(a_dest) ≈ a_dest_dense

            a_dest, _ = contract(a3, (1, -1), a4, (-2, 1))
            @test Array(a_dest) ≈ a_dest_dense
        end
    end

    @testset "matrix-matrix contraction B" begin
        a1 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a2 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a1_dense = Array(a1)
        a2_dense = Array(a2)
        a_dest, _ = contract(a1, (1, 2, -1, -2), a2, (-3, -4, 2, 1))
        a_dest_dense, _ = contract(a1_dense, (1, 2, -1, -2), a2_dense, (-3, -4, 2, 1))
        # The crossed contracted odd legs give the graded result a fermion sign that lines up with the
        # naive dense contraction only at a common codomain split, so compare through `unproject` to the
        # all-codomain split (identical on both backends).
        @test unproject(a_dest, Val(4)) ≈ a_dest_dense
    end

    @testset "matrix-matrix contraction D" begin
        a1 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a2 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a1_dense = Array(a1)
        a2_dense = Array(a2)
        a_dest, _ = contract(a1, (-1, 1, 2, -2), a2, (2, -3, 1, -4))
        a_dest_dense, _ = contract(a1_dense, (-1, 1, 2, -2), a2_dense, (2, -3, 1, -4))
        # Crossed-order contracted odd legs: compare at the all-codomain split (see contraction B).
        @test unproject(a_dest, Val(4)) ≈ a_dest_dense
    end

    @testset "matrix-matrix contraction G" begin
        a1 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a2 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a1_dense = Array(a1)
        a2_dense = Array(a2)
        a_dest, _ = contract(a1, (-1, -2, 1, 2), a2, (2, 1, -3, -4))
        a_dest_dense, _ = contract(a1_dense, (-1, -2, 1, 2), a2_dense, (2, 1, -3, -4))
        # Crossed-order contracted odd legs: compare at the all-codomain split (see contraction B).
        @test unproject(a_dest, Val(4)) ≈ a_dest_dense
    end

    @testset "full contraction to a scalar (rank-0)" begin
        # A full contraction collapses to a rank-0 graded array. The rank-0 unmatricize is
        # sign-free (a 1×1 block, no permute), so all fermion signs come from the matricize
        # twist and must still reach the scalar. Legs (r,r,dr,dr) contracted with
        # (dr,dr,r,r): parallel pairing has no twist, swapping the first two contracted (odd)
        # legs is one transposition and twists by -1.
        a1 = randn_blockdiagonal(elt, (r_odd, r_odd, dual(r_odd), dual(r_odd)))
        a2 = randn_blockdiagonal(elt, (dual(r_odd), dual(r_odd), r_odd, r_odd))
        a1_dense = Array(a1)
        a2_dense = Array(a2)

        parallel = contractalign((), a1, (-1, -2, -3, -4), a2, (-1, -2, -3, -4))
        # Rank-0 result is a graded array.
        @test parallel isa GradedArray{elt, <:Any, 0}
        @test Array(parallel) ≈
            contractalign((), a1_dense, (-1, -2, -3, -4), a2_dense, (-1, -2, -3, -4))

        crossed = contractalign((), a1, (-1, -2, -3, -4), a2, (-2, -1, -3, -4))
        @test crossed isa GradedArray{elt, <:Any, 0}
        @test Array(crossed) ≈
            -1 * contractalign((), a1_dense, (-1, -2, -3, -4), a2_dense, (-2, -1, -3, -4))
    end
end

# One block per diagonal sector, each filled with a constant, for pinning exact fermion-sign
# golden values.
function const_blockdiagonal(elt::Type, axs::Tuple, vals)
    a = zeros(elt, axs...)
    N = ndims(a)
    with_block_indexing() do
        for (i, v) in enumerate(vals)
            block_sectors = ntuple(d -> eachstructureaxis(axs[d])[i], N)
            block_dims = ntuple(d -> blocklengths(axs[d])[i], N)
            a[Block(ntuple(Returns(i), N)...)] =
                UniqueSectorArray(fill(elt(v), block_dims...), block_sectors)
        end
    end
    return a
end

@testset "matricize applies the fermionic bend sign" begin
    r = gradedrange([fP0 => 1, fP1 => 1])
    a = const_blockdiagonal(Float64, (r, dual(r)), (1, 2))   # (even,even)=1, (odd,odd)=2
    # Bending 0 or 1 leg into the domain: no reversal sign.
    @test vec(Array(matricize(a, Val(2)))) ≈ [1, 2, 0, 0]
    @test Array(matricize(a, Val(1))) ≈ [1 0; 0 2]
    # Bending both odd legs into the domain reverses them: the (odd,odd) entry is negated.
    @test vec(Array(matricize(a, Val(0)))) ≈ [1, -2, 0, 0]
    # unmatricize inverts the bend; with the check above this pins both directions. The
    # split-dependent `Array` reflects the all-domain split, where bending both odd legs down flips
    # the both-odd entry.
    @test Array(unmatricize(matricize(a, Val(0)), (), (r, r))) ≈ [1 0; 0 -2]
end

@testset "project bends the operator domain; unproject inverts it" begin
    r = gradedrange([fP0 => 1, fP1 => 1])
    # `|11⟩⟨11|`: the only nonzero is the both-odd diagonal entry.
    A = zeros(Float64, 2, 2, 2, 2)
    A[2, 2, 2, 2] = 1
    a = project(A, (r, r), (r, r))
    @test map(isdual, GradedArrays.axes(a)) == (false, false, true, true)
    # The split-dependent `Array` follows TensorKit and keeps +1 at the both-odd entry (no baked-in
    # bend sign). `unproject` recovers `A` (checked next).
    @test Array(a)[2, 2, 2, 2] ≈ 1
    @test unproject(a, Val(2)) ≈ A
    # A state (empty domain) has no domain to bend, so `unproject` is the plain conversion.
    v = zeros(Float64, 2, 2)
    v[2, 2] = 1
    s = project(v, (r, r))
    @test unproject(s, Val(2)) ≈ Array(s) ≈ v
end

@testset "contract fermion-sign golden values" begin
    r = gradedrange([fP0 => 1, fP1 => 1])
    # Reversed bond (the contracted dual leg sits on the left factor): even+odd, not even-odd.
    M = const_blockdiagonal(Float64, (r, dual(r)), (1, 2))
    N = const_blockdiagonal(Float64, (dual(r), r), (3, 5))
    @test only(Array(contractalign((), M, (1, 2), N, (1, 2)))) ≈ 13   # 1*3 + 2*5
    # Forward bond.
    A = const_blockdiagonal(Float64, (dual(r), r), (2, 3))
    B = const_blockdiagonal(Float64, (r, dual(r)), (1, 4))
    @test only(Array(contractalign((), A, (1, 2), B, (1, 2)))) ≈ 14   # 2*1 + 3*4
end

# Triangle T1(a, b*) · T2(b, c*) · T3(c, a*) to a scalar: surviving odd legs braid past the
# contracted ones, so a dropped sign shows up as contraction-order dependence.
@testset "fermionic contraction is order-invariant (eltype=$elt)" for elt in elts
    r = gradedrange([fP0 => 2, fP1 => 2])
    scalar(a) = only(Array(a))
    T1 = randn_blockdiagonal(elt, (r, dual(r)))
    T2 = randn_blockdiagonal(elt, (r, dual(r)))
    T3 = randn_blockdiagonal(elt, (r, dual(r)))
    t12, l12 = contract(T1, (1, 2), T2, (2, 3))
    s = scalar(contractalign((), t12, l12, T3, (3, 1)))
    t23, l23 = contract(T2, (2, 3), T3, (3, 1))
    @test scalar(contractalign((), T1, (1, 2), t23, l23)) ≈ s
    t13, l13 = contract(T1, (1, 2), T3, (3, 1))
    @test scalar(contractalign((), t13, l13, T2, (2, 3))) ≈ s
end

# The fused permuting `matricizeop` (folding the permute into the gather) must agree
# block-by-block with the reference two-pass `permutedimsop` then `matricize`, including
# the per-block fermion permutation sign. `U1` exercises the non-self-dual `op = conj`
# axis dualization that `FermionParity` (self-dual) hides.
@testset "fused matricizeop matches permute-then-matricize (eltype=$elt)" for elt in
    (
        Float64,
        ComplexF64,
    )
    # The two-pass permute-then-matricize that the fused `matricizeop` replaces.
    matricizeop_ref(op, a, perm_codomain, perm_domain) =
        matricize(
        permutedimsop(op, a, perm_codomain, perm_domain),
        Val(length(perm_codomain))
    )

    gb = gradedrange([U1(0) => 2, U1(1) => 3])
    gf = gradedrange([fP0 => 2, fP1 => 3])
    ro = gradedrange([fP1 => 2])
    for op in (identity, conj)
        cases = [
            (randn(elt, (gb, dual(gb))), (1,), (2,)),
            (randn(elt, (gb, dual(gb))), (2,), (1,)),
            (randn(elt, (gf, dual(gf))), (1,), (2,)),
            (randn(elt, (gf, dual(gf))), (2,), (1,)),
            (randn(elt, (gf, dual(gf), gf)), (2, 1), (3,)),
            (randn(elt, (gf, dual(gf), gf)), (3,), (1, 2)),
            (randn(elt, (ro, ro, dual(ro), dual(ro))), (3, 1), (4, 2)),
            (randn(elt, (gb, dual(gb), gb, dual(gb))), (3, 1), (2, 4)),
        ]
        for (a, perm_codomain, perm_domain) in cases
            @test matricizeop(op, a, perm_codomain, perm_domain) ≈
                matricizeop_ref(op, a, perm_codomain, perm_domain)
        end
    end
end

# The bipermutation form of `unmatricize!` folds the permutation into the scatter. Check it
# against the
# two-pass it replaces: the non-permuting `unmatricize` into codomain/domain order, then an
# array-level permute back to destination order, carrying the per-block fermion sign.
@testset "bipermuted unmatricize! matches unmatricize-then-permute (eltype=$elt)" for elt in
    (
        Float64,
        ComplexF64,
    )
    function unmatricize_ref(a_dest, m, invperm_codomain, invperm_domain)
        K = length(invperm_codomain)
        codomain_axes = ntuple(i -> axes(a_dest)[invperm_codomain[i]], K)
        domain_axes = ntuple(i -> axes(a_dest)[invperm_domain[i]], ndims(a_dest) - K)
        return permutedims(
            # `axes(a_dest)` are stored (dualized) domain axes, but `unmatricize` takes them
            # codomain-facing, so un-dualize with `conj` before the call.
            unmatricize(m, codomain_axes, conj.(domain_axes)),
            invperm((invperm_codomain..., invperm_domain...))
        )
    end

    gb = gradedrange([U1(0) => 2, U1(1) => 3])
    gf = gradedrange([fP0 => 2, fP1 => 3])
    ro = gradedrange([fP1 => 2])
    cases = [
        (randn(elt, (gb, dual(gb))), (1,), (2,)),
        (randn(elt, (gb, dual(gb))), (2,), (1,)),
        (randn(elt, (gf, dual(gf))), (1,), (2,)),
        (randn(elt, (gf, dual(gf))), (2,), (1,)),
        (randn(elt, (gf, dual(gf), gf)), (2, 1), (3,)),
        (randn(elt, (gf, dual(gf), gf)), (3,), (1, 2)),
        (randn(elt, (ro, ro, dual(ro), dual(ro))), (3, 1), (4, 2)),
        (randn(elt, (gb, dual(gb), gb, dual(gb))), (3, 1), (2, 4)),
    ]
    for (a, invperm_codomain, invperm_domain) in cases
        m = matricizeop(identity, a, invperm_codomain, invperm_domain)
        @test unmatricize!(similar(a), m, invperm_codomain, invperm_domain) ≈
            unmatricize_ref(similar(a), m, invperm_codomain, invperm_domain)
        # `unmatricizeadd!` accumulates during the same scatter (both the buffer fast path at the
        # identity bipermutation and the block-wise permute).
        α, β = elt(2), elt(-3)
        a_dest = randn(elt, axes(a))
        a_expected =
            α * unmatricize_ref(similar(a), m, invperm_codomain, invperm_domain) +
            β * a_dest
        @test unmatricizeadd!(a_dest, m, invperm_codomain, invperm_domain, α, β) ≈
            a_expected
    end
end

# With exactly one factor needing a copy, the twist goes on that one even when it is the larger, so
# it adds no copy. Pin it against the same contraction with neither factor copied, which twists the
# smaller, right factor.
@testset "twist on the only copied factor" begin
    r = gradedrange([fP0 => 2, fP1 => 3])
    s = gradedrange([fP1 => 1])
    a1 = randn((r,), (dual(r),))
    a2 = randn((dual(r),), (s,))
    c_ref, = contract(a1, (1, -1), a2, (-1, 2))
    a1p = permutedims(a1, (2, 1))
    c, = contract(a1p, (-1, 1), a2, (-1, 2))
    @test Array(c) ≈ Array(c_ref)
    @test axes(c) == axes(c_ref)
end

# A graded contraction runs GradedArrays' own matricized algorithm by default and goes through
# TensorKit when given a TensorOperations backend. Both have to place the same fermion signs.
@testset "TensorKit contraction matches the graded one (eltype=$elt, arraytype=$arrayt)" for elt in
        (
            Float64,
            ComplexF64,
        ),
        arrayt in arraytypes

    dev = adapt(arrayt)
    r = gradedrange([fP0 => 2, fP1 => 1])
    for rc in (r, dual(r))
        a1 = dev(randn(elt, (r, rc), (r,)))
        a2 = dev(randn(elt, (r,), (rc, dual(r))))
        l1, l2 = (:i, :j, :k), (:k, :l, :m)
        operands = (
            (a1, l1, a2, l2), (a2, l2, a1, l1),
            (TensorAlgebra.conjed(a1), l1, TensorAlgebra.conjed(a2), l2),
        )
        for (b1, labels1, b2, labels2) in operands
            c, = contract(b1, labels1, b2, labels2)
            for kwargs in (
                    (; backend = TO.DefaultBackend()),
                    (; backend = TO.StridedBLAS()),
                    (;
                        alg = MatricizeContract(;
                            permute_alg = DirectPermute(; backend = TO.StridedNative())
                        ),
                    ),
                )
                c_alt, = contract(b1, labels1, b2, labels2; kwargs...)
                @test axes(c_alt) == axes(c)
                @test Array(c_alt) ≈ Array(c)
            end
        end
    end
end

# The right factor of a contraction takes a fast path when its bipermutation is the identity on
# its stored split: the stored matrix directly when the contraction twist is a no-op, a plain
# copy twisted in place when it is not. Pin both against the permuted spelling of the same
# operand, which takes the generic permute-then-twist path, and check the source is not mutated.
@testset "right-factor identity fast path matches the permuted path (eltype=$elt)" for elt in
    (
        Float64,
        ComplexF64,
    )
    r = gradedrange([fP0 => 2, fP1 => 3])
    for rc in (r, dual(r))
        a1 = randn(elt, (r,), (rc,))
        a2 = randn(elt, (rc,), (r,))
        a2_dense_before = Array(a2)
        c_fast, = contract(a1, (1, -1), a2, (-1, 2))
        a2p = permutedims(a2, (2, 1))
        c_ref, = contract(a1, (1, -1), a2p, (2, -1))
        @test Array(c_fast) ≈ Array(c_ref)
        @test axes(c_fast) == axes(c_ref)
        @test Array(a2) ≈ a2_dense_before
        # Graded operands stay on the generic algorithm: the twist comes from the graded
        # `contractpermconjadd!` kernel that the right factor's type selects, not from an
        # algorithm of their own.
        @test TensorAlgebra.default_algorithm(
            TensorAlgebra.contract!, Tuple{typeof(a1), typeof(a1), typeof(a2)}
        ) === MatricizeContract()
        # With a non-dual contracted (codomain) leg no twist is needed, so the kernel uses the
        # stored matrix itself; with a dual one the twist goes on a copy.
        @test GradedArrays.needs_contraction_twist(false, a2, (1,)) == isdual(rc)
        if isdual(rc)
            m = GradedArrays.twisted_matricizeconj(false, a2, (1,), (2,), :codomain)
            @test m !== matricize(a2)
        end
        @test_throws ArgumentError GradedArrays.twisted_matricizeconj(
            false, a2, (1,), (2,), :codmain
        )
    end
end

# The contraction kernel lays out the product four ways (the contracted legs in either operand's
# storage order, times `a1 * a2` or `a2 * a1`) and picks by which operands it can use in place, so
# vary the stored leg orders and splits to reach each one. The reference permutes both operands
# eagerly into the `a1 * a2` layout, which needs no further copy, then permutes the product into
# the destination's storage. `U1` checks the plain fold and `fZ2` the contraction twist, which the
# `a2 * a1` layouts place on the other factor.
@testset "graded contraction in every storage layout (eltype=$elt)" for elt in
    (
        Float64,
        ComplexF64,
    )
    for g in (
                gradedrange([U1(0) => 1, U1(1) => 2, U1(-1) => 1]),
                gradedrange([fP0 => 2, fP1 => 1]),
            ),
            (op1, op2) in ((identity, identity), (conj, identity), (conj, conj)),
            # Arrows on the contracted legs `j` and `k`: all out, mixed, all in. Whether the twist
            # applies is decided on one factor's contracted legs, so the uniform cases tell the two
            # factors apart.
            axs_a in ((g, g, g), (g, dual(g), g), (g, dual(g), dual(g)))

        # `a[i, j, k] b[k, j, l] -> c[i, l]`.
        axs_b = map(ax -> op2(dual(op1(ax))), (axs_a[3], axs_a[2]))
        axs_b = (axs_b..., dual(g))
        # Stored leg orders that put the contracted legs in either order on either side.
        for pa in ((1, 2, 3), (1, 3, 2), (2, 3, 1), (3, 2, 1)),
                pb in ((1, 2, 3), (2, 1, 3), (3, 2, 1), (3, 1, 2)),
                nca in (1, 2), ncb in (1, 2)

            stored_a, stored_b = map(i -> axs_a[i], pa), map(i -> axs_b[i], pb)
            ap = randn(elt, stored_a[1:nca], map(dual, stored_a[(nca + 1):end]))
            bp = randn(elt, stored_b[1:ncb], map(dual, stored_b[(ncb + 1):end]))
            # Positions of `a`'s and `b`'s logical legs in the stored arrays.
            ia, ib = invperm(pa), invperm(pb)
            a_ref = permutedimsop(op1, ap, (ia[1],), (ia[2], ia[3]))
            b_ref = permutedimsop(op2, bp, (ib[2], ib[1]), (ib[3],))
            c_ref, = contract(a_ref, (1, 2, 3), b_ref, (2, 3, 4))
            for pc in ((1, 2), (2, 1)), ncc in 0:2
                c_expected = permutedimsop(identity, c_ref, pc[1:ncc], pc[(ncc + 1):end])
                c = zero(c_expected)
                contractpermopadd!(
                    c, pc[1:ncc], pc[(ncc + 1):end],
                    op1, ap, (ia[1],), (ia[2], ia[3]),
                    op2, bp, (ib[2], ib[1]), (ib[3],),
                    true, false
                )
                @test c ≈ c_expected
            end
        end
    end
end
