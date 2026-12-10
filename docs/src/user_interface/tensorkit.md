# TensorKit compatibility

```@meta
CurrentModule = GradedArrays
```

GradedArrays.jl follows the conventions of
[TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl), and its graded spaces and graded
arrays convert to and from their TensorKit counterparts.

## Spaces

`TensorKit.ElementarySpace` converts a graded space to a TensorKit space, and [`GradedOneTo`](@ref)
converts one back. Duality carries over in both directions.

```@example tensorkit
using GradedArrays: GradedOneTo, U1, dual, gradedrange
using TensorKit: ElementarySpace
g = gradedrange([U1(0) => 1, U1(1) => 2])
V = ElementarySpace(g)
```

```@example tensorkit
ElementarySpace(dual(g)) == dual(V), GradedOneTo(V) == g
```

A TensorKit space holds each sector once, in sorted order, so a graded space with repeated or
unsorted sectors has to be fused with `fusesectors` before it converts.

## Arrays

`TensorKit.TensorMap` converts a [`GradedArray`](@ref) to a `TensorMap` with the same codomain and
domain, and [`GradedArray`](@ref) converts one back. Both conversions copy the data.

```@example tensorkit
using TensorKit: TensorMap, space
a = randn((g, g), (g,))
t = TensorMap(a)
space(t)
```

```@example tensorkit
using GradedArrays: GradedArray
GradedArray(t) == a
```

## Sectors

Every sector has a TensorKitSectors.jl counterpart, see
[TensorKitSectors compatibility](@ref) on the symmetry sectors page.
