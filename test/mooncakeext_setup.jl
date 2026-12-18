using AllocCheck: AllocCheck
using GradedArrays: GradedArray, SU2, U1, dual, fZ2, gradedrange
using JET: JET
using TensorAlgebra: TensorAlgebra

# Mooncake can't differentiate through `JLArray` (its tangent type is not an array), so these
# tests use `Array` storage only.

# Each `test_rule` call compiles for its exact argument types, which dominates the test time, so
# each code path is checked for one sector and element type: `U1` for an abelian sector, `SU2` for
# the quantum dimensions in the inner product, and `fZ2` for the fermionic signs.
test_gradedrange(::Type{U1}) = gradedrange([U1(0) => 1, U1(1) => 2, U1(-1) => 1])
test_gradedrange(::Type{SU2}) = gradedrange([SU2(0) => 2, SU2(1 // 2) => 1])
test_gradedrange(::Type{fZ2}) = gradedrange([fZ2(false) => 2, fZ2(true) => 1])

# A random array with the axes of `a` and the same codomain/domain split.
function randn_like(rng, elt::Type, a::GradedArray)
    nc = TensorAlgebra.ndims_codomain(a)
    return randn(rng, elt, axes(a)[1:nc], map(dual, axes(a)[(nc + 1):end]))
end
randn_like(rng, a::GradedArray) = randn_like(rng, eltype(a), a)
