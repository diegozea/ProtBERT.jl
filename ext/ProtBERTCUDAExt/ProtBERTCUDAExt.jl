module ProtBERTCUDAExt

# Loading CUDA.jl activates these methods for NVIDIA arrays.
# The encoder in model.jl still decides which layers to run.
# Julia selects the GPU methods from the types of their arguments.

using CUDA: CUDA, @cuda, CuArray, CuMatrix, CuStaticSharedArray, blockDim, blockIdx,
            sync_threads, threadIdx
using LinearAlgebra: Transpose
using MLDataDevices: CUDADevice
import ProtBERT

available() = CUDA.functional()

# Record both versions because the CUDA compiler supplies math functions
# such as erf. Their last few digits can change between toolkits.
function device_info(dev)
    d = isnothing(dev.device) ? CUDA.device() : dev.device
    return (; device = "cuda", processor = CUDA.name(d), ordinal = CUDA.deviceid(d),
        capability = string(CUDA.capability(d)), cuda = string(pkgversion(CUDA)),
        runtime = string(CUDA.runtime_version()),
        compiler = isdefined(CUDA, :compiler_version) ? string(CUDA.compiler_version()) : "unknown")
end

# Temporarily select the GPU that owns the parameters,
# then restore the caller's device when f finishes.
function ProtBERT.on_device(f, dev::CUDADevice)
    return isnothing(dev.device) ? f() : CUDA.device!(f, dev.device)
end

# CuArray reshapes retain their memory type. Recover it on cache hits, too.
const CUDAEncoding{B} = ProtBERT.Encoding{CuArray{Float32, 3, B}, CuArray{Float32, 4, B}}
ProtBERT.encoder_output(last::CuArray{Float32, 3, B}, hidden, att, logits) where {B} = CUDAEncoding{B}((
    last, hidden, att, logits))
ProtBERT.cache_value(value, ::CuArray{Float32, 2, B}, ::Bool) where {B} = value::CUDAEncoding{B}
ProtBERT.cache_value(value, ::CuArray{Float32, 2, B}, ::Symbol) where {B} = value::CuArray{
    Float32, 4, B}

# CUDA.jl 5 calls the library CUBLAS. Check for the workspace and descriptor
# APIs before enabling the combined multiplication and bias addition.
const cuBLAS = isdefined(CUDA, :cuBLAS) ? CUDA.cuBLAS : CUDA.CUBLAS
const HAS_CUBLASLT = isdefined(CUDA, :with_workspace) &&
                     isdefined(cuBLAS, :cublasLtMatmulPreferenceInit_internal)
if HAS_CUBLASLT
    include("affine.jl")
end

include("products.jl")
include("workspace.jl")
include("reductions.jl")
include("gradients.jl")

end
