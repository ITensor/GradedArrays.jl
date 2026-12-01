using JLArrays: JLArray

# Array types the device tests loop over. "cpu" (the default) gives `Array` and `JLArray`;
# "cuda" adds `CuArray`, so `test_args = ["cuda"]` alone runs those tests on the GPU only.
const devices = let names = filter(!startswith("--"), ARGS)
    unknown = setdiff(names, ["cpu", "cuda"])
    isempty(unknown) || error("unknown test devices $unknown; expected \"cpu\" or \"cuda\"")
    isempty(names) ? ["cpu"] : names
end
if "cuda" in devices
    using CUDA: CUDA, CuArray
end
const arraytypes = "cpu" in devices ? Any[Array, JLArray] : Any[]
if "cuda" in devices
    CUDA.functional() || error("test device \"cuda\" requested, but CUDA is not functional")
    push!(arraytypes, CuArray)
end
