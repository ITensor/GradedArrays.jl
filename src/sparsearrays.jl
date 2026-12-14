# Stored-entry interface functions owned by GradedArrays, so it does not depend on
# SparseArraysBase.

function storedlength end
function isstored end

function isstored(a::AbstractArray, I::Int...)
    @inline
    @boundscheck checkbounds(a, I...)
    return true
end
function getstoredindex end
function setstoredindex! end
function getunstoredindex end
function setunstoredindex! end
function eachstoredindex end
function storedvalues end

function getindex_sparse(a::AbstractArray, I::Int...)
    return isstored(a, I...) ? getstoredindex(a, I...) : getunstoredindex(a, I...)
end
function setindex!_sparse(a::AbstractArray, value, I::Int...)
    isstored(a, I...) ? setstoredindex!(a, value, I...) : setunstoredindex!(a, value, I...)
    return a
end
