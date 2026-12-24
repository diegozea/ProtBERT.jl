# The formulas live in model.jl. These CPU methods do the same work with reusable arrays
# and numerical libraries. With Float32, even changing the order of a long sum can change
# the last bits of the answer. That is why several loops below follow a specific order.

import LinearAlgebra
import Libdl
import oneDNN_jll
import SLEEF_jll

# Intel oneDNN C API, version 3.5.3 (oneapi/dnnl/dnnl_types.h).
# The official BertForMaskedLM CPU operator selects eltwise_gelu_erf.
const _dnnl = isdefined(oneDNN_jll, :libdnnl) ? oneDNN_jll.libdnnl : ""
const _DHandle = Ptr{Cvoid}
const _DRef = Ref{_DHandle}
struct _DnnlArg
    arg::Cint
    memory::_DHandle
end
_dnnl_check(status) = iszero(status) || error("oneDNN GELU failed with status $status")

# Use one thread by default. With multithreaded
# OpenBLAS, oneDNN's idle OpenMP workers can otherwise occupy the same cores
# throughout the next projection. Scope the override to one synchronous call
# and use only the OpenMP runtime linked by the installed oneDNN library.
function dnnl_gelu!(y::Matrix{Float32}, x::Matrix{Float32}, limit = 1, dy = nothing)
    isnothing(dy) || size(dy) == size(x) || throw(DimensionMismatch("invalid GELU gradient"))
    size(y) == size(x) || throw(DimensionMismatch("GELU input and output sizes differ"))
    isempty(x) && return y
    handle = oneDNN_jll.libdnnl_handle
    get_threads = Libdl.dlsym_e(handle, :omp_get_max_threads)
    set_threads = Libdl.dlsym_e(handle, :omp_set_num_threads)
    if get_threads == C_NULL || set_threads == C_NULL
        return _run_gelu!(y, x, dy)
    end
    previous = ccall(get_threads, Cint, ())
    previous <= limit && return _run_gelu!(y, x, dy)
    ccall(set_threads, Cvoid, (Cint,), limit)
    try
        return _run_gelu!(y, x, dy)
    finally
        ccall(set_threads, Cvoid, (Cint,), previous)
    end
end

dnnl_gelu(x::Matrix{Float32}) = dnnl_gelu!(similar(x), x)

# oneDNN calls a prepared operation a primitive. First describe the arrays and
# calculation, then give oneDNN access to the data, run it and wait for it to finish.
# A supplied dy asks for the derivative of GELU instead of its value.
function _run_gelu!(y, x, dy)
    engine, stream, md, pd, op, source, dest = ntuple(_ -> Ref{_DHandle}(C_NULL), 7)
    bwd, grad = Ref{_DHandle}(C_NULL), Ref{_DHandle}(C_NULL)
    try
        _dnnl_check(ccall((:dnnl_engine_create, _dnnl), Cint, (_DRef, Cint, Csize_t), engine, 1, 0))
        _dnnl_check(
            ccall(
            (:dnnl_stream_create, _dnnl), Cint, (_DRef, _DHandle, Cuint), stream, engine[], 1)
        )
        # Since GELU acts on each number independently, we can pass one flat vector.
        dims = [Int64(length(x))]
        # One-dimensional plain Float32 memory; forward-training preserves the
        # exact operator selected by the evaluation-mode PyTorch CPU module.
        _dnnl_check(
            ccall((:dnnl_memory_desc_create_with_tag, _dnnl), Cint,
            (_DRef, Cint, Ptr{Int64}, Cint, Cint), md, 1, dims, 3, 2)
        )
        _dnnl_check(
            ccall((:dnnl_eltwise_forward_primitive_desc_create, _dnnl), Cint,
            (_DRef, _DHandle, Cint, Cint, _DHandle, _DHandle, Float32, Float32, _DHandle),
            pd, engine[], 64, 49, md[], md[], 0.0f0, 0.0f0, C_NULL)
        )
        if !isnothing(dy)
            _dnnl_check(ccall((:dnnl_eltwise_backward_primitive_desc_create, _dnnl), Cint,
                (_DRef, _DHandle, Cint, _DHandle, _DHandle,
                    _DHandle, Float32, Float32, _DHandle, _DHandle),
                bwd, engine[], 49, md[], md[], md[], 0.0f0, 0.0f0, pd[], C_NULL))
        end
        descriptor = isnothing(dy) ? pd[] : bwd[]
        _dnnl_check(ccall((:dnnl_primitive_create, _dnnl), Cint, (_DRef, _DHandle), op, descriptor))
        # The library borrows pointers into Julia arrays. Keep those arrays
        # alive until the stream has finished reading and writing them.
        GC.@preserve x y dy begin
            _dnnl_check(
                ccall((:dnnl_memory_create, _dnnl), Cint,
                (_DRef, _DHandle, _DHandle, _DHandle), source, md[], engine[], pointer(x))
            )
            _dnnl_check(
                ccall((:dnnl_memory_create, _dnnl), Cint,
                (_DRef, _DHandle, _DHandle, _DHandle), dest, md[], engine[], pointer(y))
            )
            args = if isnothing(dy)
                [_DnnlArg(1, source[]), _DnnlArg(17, dest[])]
            else
                _dnnl_check(ccall((:dnnl_memory_create, _dnnl), Cint,
                    (_DRef, _DHandle, _DHandle, _DHandle), grad, md[], engine[], pointer(dy)))
                [_DnnlArg(1, source[]), _DnnlArg(129, dest[]), _DnnlArg(145, grad[])]
            end
            _dnnl_check(
                ccall((:dnnl_primitive_execute, _dnnl), Cint,
                (_DHandle, _DHandle, Cint, Ptr{_DnnlArg}), op[], stream[], length(args), args)
            )
            _dnnl_check(ccall((:dnnl_stream_wait, _dnnl), Cint, (_DHandle,), stream[]))
        end
    finally
        # A setup step can fail partway through. Release only the handles
        # created so far, starting with the ones that depend on the others.
        for memory in (grad[], dest[], source[])
            memory == C_NULL || ccall((:dnnl_memory_destroy, _dnnl), Cint, (_DHandle,), memory)
        end
        op[] == C_NULL || ccall((:dnnl_primitive_destroy, _dnnl), Cint, (_DHandle,), op[])
        bwd[] == C_NULL || ccall((:dnnl_primitive_desc_destroy, _dnnl), Cint, (_DHandle,), bwd[])
        pd[] == C_NULL || ccall((:dnnl_primitive_desc_destroy, _dnnl), Cint, (_DHandle,), pd[])
        md[] == C_NULL || ccall((:dnnl_memory_desc_destroy, _dnnl), Cint, (_DHandle,), md[])
        stream[] == C_NULL || ccall((:dnnl_stream_destroy, _dnnl), Cint, (_DHandle,), stream[])
        engine[] == C_NULL || ccall((:dnnl_engine_destroy, _dnnl), Cint, (_DHandle,), engine[])
    end
    return y
end

# Julia BLAS multiplies into one output, then adds the learned bias in place.
function cpu_gemm(x, weight, bias)
    y = weight * x
    y .+= bias
    return y
end

# Scratch belongs to one forward, never to the model. The projected column
# buffer can be reused as soon as its heads are split or a residual is applied.
# Attention requested by the caller is copied to head × query × key order
# before the following layer reuses scores. Save requested hidden states
# before either residual in the next block writes to normalized.
abstract type AbstractEncoderWorkspace end

struct CPUWorkspace{B, Layout} <: AbstractEncoderWorkspace
    backend::B
    head_layout::Layout
    projection::Matrix{Float32}
    normalized::Matrix{Float32}
    intermediate::Matrix{Float32}
    query::Array{Float32, 3}
    key::Array{Float32, 3}
    scores::Array{Float32, 3}
end

encoder_workspace(backend, x, layer, heads, tokens, batchsize) = backend

function encoder_workspace(backend::Union{Val{:default}, Val{:torch_mkl}}, x::Matrix{Float32},
        layer, heads, tokens, batchsize)
    intermediate = similar(x, size(layer.up.weight, 1), size(x, 2))
    query = similar(x, size(x, 1) ÷ heads, tokens, heads * batchsize)
    # Each token can attend to every token in its own sequence. Doubling
    # the padded length therefore takes four times as much space for these scores.
    scores = similar(x, tokens, tokens, heads * batchsize)
    layout = backend === Val(:torch_mkl) && batchsize == 1 ? Val(:interleaved) : Val(:contiguous)
    return CPUWorkspace(
        backend, layout, similar(x), similar(x), intermediate, query, similar(query), scores)
end

retain_hidden(work, x) = x
retain_hidden(::CPUWorkspace, x) = copy(x)

function residual(work::CPUWorkspace, x, update, norm, epsilon)
    # Finish reading the previous residual before reusing its storage.
    update .+= x
    return cpu_layernorm!(work.normalized, update, norm, epsilon)
end

# Gather and sum one token at a time. This avoids three feature × token × batch
# arrays and preserves the exact addition order in the reference encoder.
function embedding_sum(word::Matrix{Float32}, segment::Matrix{Float32}, position::Matrix{Float32}, input)
    x = similar(word, size(word, 1), length(input.ids))
    for i in eachindex(input.ids, input.segments, input.positions)
        @views x[:, i] .= word[:, input.ids[i]] .+ segment[:, input.segments[i]] .+
                          position[:, input.positions[i]]
    end
    return x
end

affine(work::CPUWorkspace, x, p) = project!(work.projection, work.backend, x, p.weight, p.bias)

function attention_dots!(scores, ::Val{:default}, k, q)
    return NNlib.batched_mul!(scores, NNlib.batched_transpose(k), q)
end

attention_dots(work::CPUWorkspace, k, q) = attention_dots!(work.scores, work.backend, k, q)

# Splitting and joining heads both swap the middle axes. Copy one contiguous
# feature vector per iteration on CPU. Other backends keep their native kernel.
reorder_heads!(dest, src) = permutedims!(dest, src, (1, 3, 2, 4))
function reorder_heads!(dest::Array{Float32, 4}, src::Array{Float32, 4})
    depth, rows, cols, batches = size(src)
    size(dest) == (depth, cols, rows, batches) ||
        throw(DimensionMismatch("incompatible head layout"))
    Base.mightalias(dest, src) && throw(ArgumentError("head buffers must be distinct"))
    @inbounds for b in 1:batches, j in 1:rows, i in 1:cols
        @simd for d in 1:depth
            dest[d, i, j, b] = src[d, j, i, b]
        end
    end
    return dest
end

# Once KᵀQ has been evaluated both head buffers are free. V replaces Q and
# the attention context replaces K. Joining the heads uses Q's storage again.
function project_heads(
        work::AbstractEncoderWorkspace, x, p, ::Val{N}, heads, tokens, batchsize) where {N}
    projected = affine(work, x, getproperty(p, N))
    output = N === :key ? work.key : work.query
    src = reshape(projected, :, heads, tokens, batchsize)
    dest = reshape(output, :, tokens, heads, batchsize)
    reorder_heads!(dest, src)
    return output
end

attention_values!(out, ::Val{:default}, v, p) = NNlib.batched_mul!(out, v, p)
attention_values(work::CPUWorkspace, v, p) = attention_values!(work.key, work.backend, v, p)

function join_heads(work::AbstractEncoderWorkspace, context, heads, tokens, batchsize)
    source = reshape(context, :, tokens, heads, batchsize)
    dest = reshape(work.query, :, heads, tokens, batchsize)
    return reorder_heads!(dest, source)
end

masked_softmax(work::CPUWorkspace, scores, mask, scale) = masked_softmax(work.backend, scores, mask, scale)

# The pretrained heads have depth 64. Dividing by 8 and multiplying by
# 1/8 round identically. An unpadded batch also needs no per-score mask.
function scale_scores!(scores, mask, scale, excluded)
    if scale == 8.0f0 && all(mask)
        scores .*= 0.125f0
    else
        scores .= ifelse.(mask, scores ./ scale, excluded)
    end
    return scores
end

function masked_softmax(::Val{:default}, scores::Array{Float32}, mask, scale)
    scale_scores!(scores, mask, scale, -Inf32)
    return NNlib.softmax!(scores; dims = 1)
end

function hidden_activation!(dest, backend, up)
    if oneDNN_jll.is_available()
        # Reuse the four-thread team on the reference MKL path, respecting
        # smaller application limits. The backward pass needs the input.
        limit = backend === Val(:torch_mkl) ? REFERENCE_BLAS_THREADS : 1
        return dnnl_gelu!(dest, up, limit)
    end
    return map!(torch_gelu, dest, up)
end
hidden_activation(backend, ::Val{:native}, x::Matrix{Float32}) = hidden_activation!(similar(x), backend, x)

function feedforward(work::CPUWorkspace, ::Val{:native}, x, p)
    up = project!(work.intermediate, work.backend, x, p.up.weight, p.up.bias)
    return affine(work, hidden_activation!(up, work.backend, up), p.down)
end

function project!(y, ::Val{:default}, x, weight, bias)
    LinearAlgebra.mul!(y, weight, x)
    y .+= bias
    return y
end

# The reference used four threads. Even with the same MKL, changing the team
# size changes the reduction of the 4096-to-1024 projection.
const REFERENCE_BLAS_THREADS = 4
blas_threads(::Val{:torch_mkl}) = REFERENCE_BLAS_THREADS
blas_threads(::Val{:default}) = LinearAlgebra.BLAS.get_num_threads()

# Only pretrained encoders have verification probes. A missing or incompatible
# optional library leaves ordinary inference on Julia's active BLAS.
function cpu_profile(::Nothing, device)
    device === :cpu || return Val(:default)
    ext = Base.get_extension(@__MODULE__, :ProtBERTMKLExt)
    available = !isnothing(ext) && isnothing(ext.platform_error())
    return available ? Val(:torch_mkl) : Val(:default)
end

# Omitting the option allows a fallback. Explicitly requesting :auto or :torch_mkl
# means the caller requires a supported installation, so report any problem.
function cpu_profile(name, device)
    name === :default && return Val(:default)
    name in (:auto, :torch_mkl) ||
        throw(ArgumentError("cpu_math must be :default, :auto or :torch_mkl"))
    device === :cpu || throw(ArgumentError("cpu_math=:$name requires CPU inference"))
    ext = Base.get_extension(@__MODULE__, :ProtBERTMKLExt)
    isnothing(ext) && throw(ArgumentError(
        "no verified CPU backend loaded for cpu_math=:$name. Load MKL_jll 2022.2.0+0 first, " *
        "or explicitly choose cpu_math=:default for ordinary Julia BLAS arithmetic."
    ))
    ext.check_platform()
    # Only one configuration passed the independent full-model comparisons.
    # :auto also checks this installation after the weights have been loaded.
    return Val(:torch_mkl)
end

const libsleef = isdefined(SLEEF_jll, :libsleef) ? SLEEF_jll.libsleef : ""
sleef_exp(x::Float32) = ccall((:Sleef_expf_u10, libsleef), Float32, (Float32,), x)

function exp_column!(values, vmax)
    @inbounds for i in eachindex(values)
        values[i] = sleef_exp(values[i] - vmax)
    end
end

# Follow the AVX512 reduction tree of ATen v2.4.1 on any Julia CPU.
# The same tree serves the maximum, sum and softmax derivative. Independent
# lanes let LLVM vectorize without reassociating floating-point operations.
@inline function reduce_lanes(update::F, combine::G, lanes, n) where {F, G}
    for start in 17:16:(n - 15)
        prior = lanes
        lanes = ntuple(i -> update(prior[i], start + i - 1), Val(16))
    end
    r = rem(n, 16)
    if r != 0
        # A partial vector updates only its first r lanes.
        prefix = lanes
        lanes = ntuple(i -> i <= r ? update(prefix[i], n - r + i) : prefix[i], Val(16))
    end
    # A lane is one running subtotal. Pair the first eight lanes with the last
    # eight, then halve the number of subtotals again until only one result remains.
    final = lanes
    b = ntuple(i -> combine(final[i], final[i + 8]), Val(8))
    c = ntuple(i -> combine(b[i], b[i + 4]), Val(4))
    return combine(combine(c[1], c[3]), combine(c[2], c[4]))
end

@inline function column_reduce(op::F, x) where {F}
    length(x) < 16 && return foldl(op, x)
    lanes = ntuple(i -> @inbounds(x[i]), Val(16))
    return reduce_lanes(op, lanes, length(x)) do acc, i
        op(acc, @inbounds(x[i]))
    end
end
column_max(x) = column_reduce((a, b) -> ifelse(b > a, b, a), x)
column_sum(x) = column_reduce(+, x)

# PyTorch v2.4.1 SoftMaxKernel.cpp and ATen/cpu/vec/functional_base.h.
# AVX512 reduces each complete 16-lane vector, then folds the lanes by halves.
# Short rows instead use a scalar-ordered sum. See LICENSES/PyTorch-BSD.txt.
function softmax_columns!(a::Array{Float32}, exponentiate!::F = exp_column!) where {F}
    SLEEF_jll.is_available() || return NNlib.softmax(a; dims = 1)
    width = size(a, 1)
    cols = reshape(a, width, :)
    @inbounds for col in axes(cols, 2)
        values = view(cols, :, col)
        # Subtract the largest score so the largest exponential is 1. Dividing by
        # the sum turns the column into probabilities and cancels that common shift.
        exponentiate!(values, column_max(values))
        scale = inv(column_sum(values))
        for i in 1:width
            cols[i, col] *= scale
        end
    end
    return a
end
