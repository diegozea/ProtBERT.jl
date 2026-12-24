# CUDA.jl selects TF32 for some shapes when the caller uses FAST_MATH.
# Request Float32 for these products without changing the caller's math mode.
# cuBLAS is in device pointer mode. Transfer alpha and beta once per forward.
gemm_scalars() = (CUDA.CuRef{Float32}(1.0f0), CUDA.CuRef{Float32}(0.0f0))

# The third axis enumerates independent matrix pairs, one per attention
# head and sequence. The GPU can multiply them all in one call.
# 'T' reads the corresponding matrix transposed and 'N' keeps its usual orientation.
function batched_product!(y, trans, a, b, scalars = gemm_scalars(), right = 'N')
    m, k = trans == 'N' ? size(a)[1:2] : reverse(size(a)[1:2])
    depth, n = right == 'N' ? size(b)[1:2] : reverse(size(b)[1:2])
    heads = size(b, 3)
    depth == k && size(a, 3) == heads || throw(DimensionMismatch("invalid batched product axes"))
    size(y) == (m, n, heads) || throw(DimensionMismatch("invalid batched output axes"))
    # A stride counts how many array entries to skip. The second stride
    # advances by one column, and the third advances to the next matrix.
    cuBLAS.cublasGemmStridedBatchedEx(cuBLAS.handle(), trans, right, m, n, k,
        scalars[1], a, Float32, stride(a, 2), stride(a, 3),
        b, Float32, stride(b, 2), stride(b, 3),
        scalars[2], y, Float32, m, m * n, heads,
        cuBLAS.CUBLAS_COMPUTE_32F_PEDANTIC, cuBLAS.CUBLAS_GEMM_DEFAULT)
    return y
end

function batched_product(trans, a, b, right = 'N')
    rows = size(a, trans == 'N' ? 1 : 2)
    y = similar(b, rows, size(b, right == 'N' ? 2 : 1), size(b, 3))
    return batched_product!(y, trans, a, b, gemm_scalars(), right)
end

# Backward products use the same Float32 contract, even if a caller has
# selected CUDA.FAST_MATH. No process or task math setting is changed.
function ProtBERT.head_product(
        ::Val{:default}, a::CuArray{Float32, 3}, b::CuArray{Float32, 3}, ta, tb)
    return batched_product(ta ? 'T' : 'N', a, b, tb ? 'T' : 'N')
end

function ProtBERT.product(::Val{:default}, a::CuMatrix{Float32}, b::CuMatrix{Float32}, ta, tb)
    m, k = ta ? reverse(size(a)) : size(a)
    k == size(b, tb ? 2 : 1) || throw(DimensionMismatch("invalid CUDA gradient product"))
    n = size(b, tb ? 1 : 2)
    y = similar(a, m, n)
    alpha, beta = gemm_scalars()
    cuBLAS.cublasGemmEx(cuBLAS.handle(), ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k,
        alpha, a, Float32, stride(a, 2), b, Float32, stride(b, 2),
        beta, y, Float32, m, cuBLAS.CUBLAS_COMPUTE_32F_PEDANTIC, cuBLAS.CUBLAS_GEMM_DEFAULT)
    return y
end

function ProtBERT.attention_dots(::Val{:default}, k::CuArray{Float32, 3}, q::CuArray{Float32, 3}, batchsize)
    # Match the layout after combining the batch and head axes in PyTorch.
    batchsize == 1 && return batched_product('T', k, q)
    return batched_product('N', permutedims(k, (2, 1, 3)), q)
end

ProtBERT.attention_values(::Val{:default}, v::CuArray{Float32, 3}, p::CuArray{
    Float32, 3}) = batched_product('N', v, p)

# Older devices or unsupported layouts can lack a fused cuBLASLt algorithm.
# Reuse the same Float32 contract with a single matrix per batch.
function fallback_affine!(y, x, w, bias, trans)
    weights = reshape(w, size(w)..., 1)
    input = reshape(x, size(x)..., 1)
    batched_product!(reshape(y, size(y)..., 1), trans ? 'T' : 'N', weights, input)
    length(bias) == size(y, 1) || throw(DimensionMismatch("invalid affine bias"))
    y .+= bias
    return y
end

affine_output(x, w, trans) = similar(x, size(w, trans ? 2 : 1), size(x, 2))
fallback_affine(x, w, bias, trans) = fallback_affine!(affine_output(x, w, trans), x, w, bias, trans)

# A row-major projection is a lazy transpose of a contiguous CuMatrix.
# Flip the BLAS operation instead of copying the matrix on every forward.
const RowMajorProjection = Transpose{Float32, <:CuMatrix{Float32}}
cuda_affine!(y, x, w::RowMajorProjection, bias, trans, workspace) = cuda_affine!(
    y, x, parent(w), bias, !trans, workspace)
ProtBERT.product(
    backend::Val{:default}, a::RowMajorProjection, b::CuMatrix{Float32}, ta, tb) = ProtBERT.product(
    backend, parent(a), b, !ta, tb)

function cuda_affine!(y, x, w, bias, trans, workspace)
    # Try a single operation for multiplication and bias addition. Only a missing capability
    # justifies switching to the two-step calculation. Other errors should reach the caller.
    if HAS_CUBLASLT && cuBLAS.version() >= v"12"
        candidate = try
            lt_affine!(y, x, w, bias, trans, workspace)
        catch err
            err isa cuBLAS.CUBLASError &&
            err.code in (cuBLAS.CUBLAS_STATUS_NOT_SUPPORTED, cuBLAS.CUBLAS_STATUS_ARCH_MISMATCH) ||
                rethrow()
            nothing
        end
        isnothing(candidate) || return candidate
    end
    return fallback_affine!(y, x, w, bias, trans)
end

cuda_affine(x, w, bias, trans) = cuda_affine!(
    affine_output(x, w, trans), x, w, bias, trans, nothing)

ProtBERT.affine(::Val{:default}, x::CuMatrix{Float32}, p) = cuda_affine(x, p.weight, p.bias, false)
ProtBERT.decode(::Val{:default}, x::CuMatrix{Float32}, ps) = cuda_affine(x, ps.embedding.word, ps.mlm.bias, true)
