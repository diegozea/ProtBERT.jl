module ProtBERTMKLExt

# Julia loads this extension when the application loads both ProtBERT
# and MKL_jll. Selected models can call Intel's matrix library
# directly while other Julia code keeps using its usual library.

import ProtBERT
import MKL_jll

function platform_error()
    Sys.islinux() && Sys.ARCH === :x86_64 && MKL_jll.is_available() ||
        return "cpu_math=:torch_mkl requires Linux x86_64 and Intel MKL"
    pkgversion(MKL_jll) == v"2022.2.0+0" ||
        return "cpu_math=:torch_mkl requires MKL_jll 2022.2.0+0"
    # The reference reductions were verified with the AVX512-SKX kernel family.
    # Linux reports these flags after OS support for vector state is established.
    supported = isfile("/proc/cpuinfo") && open("/proc/cpuinfo") do io
        for line in eachline(io)
            startswith(line, "flags") || continue
            flags = Set(split(last(split(line, ':'; limit = 2))))
            return all(
                in(flags),
                ("avx2", "fma", "avx512f", "avx512dq", "avx512cd", "avx512bw", "avx512vl")
            )
        end
        return false
    end
    supported ||
        return "cpu_math=:torch_mkl requires Linux reporting the AVX512-SKX instruction set"
    return nothing
end

function check_platform()
    reason = platform_error()
    isnothing(reason) || throw(ArgumentError(reason))
    return nothing
end

const libmkl = isdefined(MKL_jll, :libmkl_rt) ? MKL_jll.libmkl_rt : ""

# CBLAS_LAYOUT and CBLAS_TRANSPOSE from Intel's mkl_cblas.h.
# These flags tell MKL how to read a Julia matrix without copying it.
const COLUMN_MAJOR = 102
transpose_flag(trans) = trans ? 112 : 111

function _with_threads(f)
    # Intel's per-calling-thread override is scoped to the synchronous BLAS call.
    # Other tasks and the Julia process retain their previous configuration.
    count = ProtBERT.REFERENCE_BLAS_THREADS
    old = @ccall libmkl.MKL_Set_Num_Threads_Local(count::Cint)::Cint
    try
        return f()
    finally
        @ccall libmkl.MKL_Set_Num_Threads_Local(old::Cint)::Cint
    end
end

# GEMM means general matrix multiplication. The flags ta and tb say which input
# to transpose, and beta tells MKL how much of the old y to add to the product.
function gemm!(y::Matrix{Float32}, a::Matrix{Float32}, b::Matrix{Float32}, ta, tb, beta)
    m, k = ta ? reverse(size(a)) : size(a)
    k == size(b, tb ? 2 : 1) || throw(DimensionMismatch("invalid MKL product"))
    n = size(b, tb ? 1 : 2)
    size(y) == (m, n) || throw(DimensionMismatch("invalid MKL output size"))
    # The explicit ILP64 entry point is independent of libblastrampoline
    # and leaves the process-wide MKL interface unchanged.
    _with_threads() do
        @ccall libmkl.cblas_sgemm_64(
            COLUMN_MAJOR::Cint, transpose_flag(ta)::Cint, transpose_flag(tb)::Cint,
            m::Int64, n::Int64, k::Int64, 1.0f0::Float32,
            a::Ptr{Float32}, size(a, 1)::Int64,
            b::Ptr{Float32}, size(b, 1)::Int64,
            beta::Float32, y::Ptr{Float32}, m::Int64)::Cvoid
    end
    return y
end

function ProtBERT.project!(y::Matrix{Float32}, ::Val{:torch_mkl}, x::Matrix{Float32},
        w::Matrix{Float32}, b::Vector{Float32}, trans = false)
    nout, depth = trans ? reverse(size(w)) : size(w)
    size(x, 1) == depth && size(y) == (nout, size(x, 2)) && length(b) == nout ||
        throw(DimensionMismatch("invalid input, weight or bias size for MKL projection"))
    # Fill every column with the bias first. A beta of one adds the matrix
    # product to those values using the same operation as the reference model.
    y .= b
    return gemm!(y, w, x, trans, false, 1.0f0)
end

function ProtBERT.affine(backend::Val{:torch_mkl}, x::Matrix{Float32}, p)
    y = similar(x, size(p.weight, 1), size(x, 2))
    return ProtBERT.project!(y, backend, x, p.weight, p.bias)
end

function ProtBERT.decode(backend::Val{:torch_mkl}, x::Matrix{Float32}, ps)
    y = similar(x, length(ps.mlm.bias), size(x, 2))
    return ProtBERT.project!(y, backend, x, ps.embedding.word, ps.mlm.bias, true)
end

# In a single sequence the heads are regularly spaced in each Q, K and V
# projection. MKL can read those strides directly. Multiple sequences need
# the usual materialized permutation to collapse batch and head into one axis.
function ProtBERT.project_heads(
        work::ProtBERT.CPUWorkspace{Val{:torch_mkl}, Val{:interleaved}},
        x, p, ::Val{N}, heads, tokens, batchsize
) where {N}
    out = N === :key ? work.key : work.query
    y = reshape(out, :, tokens)
    params = getproperty(p, N)
    ProtBERT.project!(y, work.backend, x, params.weight, params.bias)
    # PermutedDimsArray changes how indices are read without moving the data. The strides
    # passed to MKL below tell it how far apart the tokens and heads are in memory.
    return PermutedDimsArray(reshape(y, :, heads, tokens), (1, 3, 2))
end

const HeadInput = Union{Array{Float32, 3},
    PermutedDimsArray{Float32, 3, (1, 3, 2), (1, 3, 2), Array{Float32, 3}}}

function batch_product!(y::Array{Float32, 3}, a::HeadInput, b::HeadInput, trans, trans_b = false)
    m, k, heads = trans ? (size(a, 2), size(a, 1), size(a, 3)) : size(a)
    n = size(b, trans_b ? 1 : 2)
    size(b) == (trans_b ? (n, k, heads) : (k, n, heads)) && size(y) == (m, n, heads) ||
        throw(DimensionMismatch("incompatible MKL attention matrices"))
    _with_threads() do
        @ccall libmkl.cblas_sgemm_batch_strided_64(
            COLUMN_MAJOR::Cint, transpose_flag(trans)::Cint, transpose_flag(trans_b)::Cint,
            m::Int64, n::Int64, k::Int64, 1.0f0::Float32,
            a::Ptr{Float32}, stride(a, 2)::Int64, stride(a, 3)::Int64,
            b::Ptr{Float32}, stride(b, 2)::Int64, stride(b, 3)::Int64,
            0.0f0::Float32, y::Ptr{Float32}, m::Int64, (m * n)::Int64, heads::Int64)::Cvoid
    end
    return y
end
ProtBERT.attention_dots!(out, ::Val{:torch_mkl}, k, q) = batch_product!(out, k, q, true)
ProtBERT.attention_values!(out, ::Val{:torch_mkl}, v, p) = batch_product!(out, v, p, false)
ProtBERT.attention_dots(::Val{:torch_mkl}, k::Array{Float32, 3}, q) = batch_product!(
    similar(k, size(k, 2), size(q, 2), size(k, 3)), k, q, true)
ProtBERT.attention_values(::Val{:torch_mkl}, v::Array{Float32, 3}, p) = batch_product!(
    similar(v, size(v, 1), size(p, 2), size(v, 3)), v, p, false)

function ProtBERT.product(backend::Val{:torch_mkl}, a::Matrix{Float32}, b::Matrix{Float32}, ta, tb)
    y = similar(a, size(a, ta ? 2 : 1), size(b, tb ? 1 : 2))
    return ProtBERT.product!(y, backend, a, b, ta, tb)
end

ProtBERT.product!(y::Matrix{Float32}, ::Val{:torch_mkl}, a, b, ta, tb) = gemm!(
    y, a, b, ta, tb, 0.0f0)

function ProtBERT.head_product(::Val{:torch_mkl}, a, b, ta, tb)
    y = similar(a, size(a, ta ? 2 : 1), size(b, tb ? 1 : 2), size(a, 3))
    return batch_product!(y, a, b, ta, tb)
end

# check_platform has already checked AVX512-SKX. Use the wide calling
# convention only when Julia also targets the host CPU. Generic x86-64
# builds retain the four-lane XMM ABI, including on an AVX-512 host.
const F32x4 = NTuple{4, VecElement{Float32}}
const F32x16 = NTuple{16, VecElement{Float32}}
_sleef_exp(x::F32x4) = @ccall ProtBERT.libsleef.Sleef_expf4_u10avx2128(x::F32x4)::F32x4
_sleef_exp(x::F32x16) = @ccall ProtBERT.libsleef.Sleef_expf16_u10(x::F32x16)::F32x16

# Compute the softmax exponentials in groups of N. Each VecElement
# holds one Float32 that the CPU can process alongside the others.
@inline function exp_block(values, start, vmax, ::Val{N}) where {N}
    x = ntuple(i -> VecElement(@inbounds(values[start + i - 1]) - vmax), Val(N))
    return _sleef_exp(x)
end

@inline function store_block!(values, start, y::NTuple{N}) where {N}
    ntuple(Val(N)) do i
        @inbounds values[start + i - 1] = y[i].value
    end
    return nothing
end

function exp_column!(values, vmax, width::Val{N} = Val(4)) where {N}
    length(values) < N && return ProtBERT.exp_column!(values, vmax)
    # Read the final vector before overwriting any inputs. When the length
    # isn't a multiple of N, the overlapping lanes compute the same exponent.
    last = length(values) - N + 1
    tail = exp_block(values, last, vmax, width)
    for start in 1:N:(last - 1)
        store_block!(values, start, exp_block(values, start, vmax, width))
    end
    return store_block!(values, last, tail)
end

wide_exp_column!(values, vmax) = exp_column!(values, vmax, Val(16))
function mkl_softmax!(scores)
    target = Base.JLOptions().cpu_target
    native = target != C_NULL && iszero(@ccall strcmp(target::Cstring, "native"::Cstring)::Cint)
    return ProtBERT.softmax_columns!(scores, native ? wide_exp_column! : exp_column!)
end

function ProtBERT.masked_softmax(::Val{:torch_mkl}, scores::Array{Float32}, mask, scale)
    ProtBERT.scale_scores!(scores, mask, scale, -floatmax(Float32))
    return mkl_softmax!(scores)
end
ProtBERT.token_probabilities(::Val{:torch_mkl}, logits::Array{Float32}) = mkl_softmax!(copy(logits))

end
