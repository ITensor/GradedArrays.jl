using JLArrays: JLArray
using Pkg: Pkg

# Array types the device-storage tests loop over. Test arguments "cuda", "rocm" and "metal"
# add that backend's array type, installing its package into the test environment if needed.
const arraytypes = Any[Array, JLArray]
const gpubackends = (
    "cuda" => (:CUDA, :CuArray),
    "rocm" => (:AMDGPU, :ROCArray),
    "metal" => (:Metal, :MtlArray),
)
for (arg, (pkg, arrayt)) in gpubackends
    arg in ARGS || continue
    isnothing(Base.find_package(string(pkg))) && Pkg.add(string(pkg))
    backend = Base.require(@__MODULE__, pkg)
    # `invokelatest`, since the package was loaded after this loop started running.
    Base.invokelatest(backend.functional) ||
        error("test_args has \"$arg\", but $pkg.functional() is false")
    push!(arraytypes, getproperty(backend, arrayt))
end
