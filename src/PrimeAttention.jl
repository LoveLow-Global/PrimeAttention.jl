module PrimeAttention

using Lux
using Primes
using KernelAbstractions
using ChainRulesCore: ChainRulesCore, AbstractZero, NoTangent, ZeroTangent, unthunk
using LinearAlgebra: mul!

# Include sub-files
include("kernel.jl")
include("ka_kernels.jl")
include("attention.jl")
include("layer.jl")

# Export the generic layer and the specific constructors
export SparseIndexAttention,
    PrimeSelfAttention, SquareSelfAttention, MianChowlaSelfAttention

end # module
