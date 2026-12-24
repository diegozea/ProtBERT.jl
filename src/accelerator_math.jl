# Float32 reduction order adapted from PyTorch 2.4.1 layer_norm_kernel.cu
# and PersistentSoftmax.cuh. See ../LICENSES/PyTorch-BSD.txt. Synchronization
# uses workgroup memory on all backends, without vendor-specific warp intrinsics.
using GPUArraysCore: AbstractGPUArray
using KernelAbstractions: @kernel, @index, @synchronize, @localmem, get_backend

# A kernel runs many copies of a small function in parallel on a GPU.
# Here a group of workers shares one token's features. The local index
# identifies a worker within the group and the group index picks the token.

# Each work item owns two groups of four adjacent features. Keep the eight
# values across the reduction so the residual can alias the destination.
@inline feature_index(tid, k) = 4 * (tid - 1) + (k > 4 ? 508 : 0) + k
@inline function residual_values(tid, col, x, skip)
    return ntuple(Val(8)) do k
        i = feature_index(tid, k)
        @inbounds isnothing(skip) ? x[i, col] : x[i, col] + skip[i, col]
    end
end

@kernel function welford_1024!(out, @Const(x), @Const(gamma), @Const(beta), eps, skip, stats)
    tid = @index(Local, Linear)
    col = @index(Group, Linear)
    shared = @localmem Float32 (128, 2)
    mu = 0.0f0
    s = 0.0f0
    # Each of the 128 workers reads eight of the 1024 features. It adds the residual
    # if present, then computes its own mean and sum of squared deviations.
    values = residual_values(tid, col, x, skip)
    @inbounds for k in 1:8
        v = values[k]
        dx = v - mu
        mu = fma(dx, inv(Float32(k)), mu)
        s = fma(dx, v - mu, s)
    end
    shared[tid, 1] = mu
    shared[tid, 2] = s
    # Wait for every worker to write its results before reading a neighbor's. Repeat that
    # wait after each round of combining pairs, even for workers that no longer have a pair.
    @synchronize
    for (shift, count) in ((16, 8.0f0), (8, 16.0f0), (4, 32.0f0), (2, 64.0f0),
        (1, 128.0f0), (64, 256.0f0), (32, 512.0f0))
        if (shift < 32 && (tid - 1) % 32 < shift) ||
           (shift >= 32 && tid <= shift && (tid - 1) % 32 == 0)
            a = shared[tid, 1]
            b = shared[tid + shift, 1]
            delta = a - b
            shared[tid, 1] = 0.5f0 * (a + b)
            shared[tid, 2] = fma(delta * delta * count, 0.5f0, shared[tid, 2] +
                                                               shared[tid + shift, 2])
        end
        @synchronize
    end
    # The first slot now describes the whole token. All workers use the same mean and
    # inverse scale, then apply the learned gamma and beta for their own features.
    mu = shared[1, 1]
    sigma = @fastmath inv(sqrt(shared[1, 2] / 1024.0f0 + eps))
    if !isnothing(stats) && tid == 1
        stats[1, col] = mu
        stats[2, col] = sigma
    end
    @inbounds for k in 1:8
        i = feature_index(tid, k)
        out[i, col] = fma((values[k] - mu) * sigma, gamma[i], beta[i])
    end
end

function layernorm(x::AbstractGPUArray{Float32, 2}, p, eps)
    size(x, 1) == 1024 || return normalize_features(x, p, eps)
    return accelerator_layernorm!(similar(x), x, p, eps)
end

function accelerator_layernorm!(y, x, p, eps, skip = nothing, stats = nothing)
    welford_1024!(get_backend(x), 128)(
        y, x, p.weight, p.bias, eps, skip, stats; ndrange = size(x, 2) * 128)
    return y
end
# For softmax each group handles one column of scores. First agree on a maximum for
# numerical stability, then on a sum so that every worker divides by the same number.
@kernel function ordered_softmax!(out, @Const(scores), width, nlanes)
    lane = @index(Local, Linear)
    col = @index(Group, Linear)
    scratch = @localmem Float32 (32,)
    vmax = -Inf32
    @inbounds for i in lane:nlanes:width
        vmax = max(vmax, scores[i, col])
    end
    scratch[lane] = vmax
    @synchronize
    for shift in (16, 8, 4, 2, 1)
        if shift < nlanes && lane <= shift
            scratch[lane] = max(scratch[lane], scratch[lane + shift])
        end
        @synchronize
    end
    vmax = scratch[1]
    @synchronize
    total = 0.0f0
    @inbounds for i in lane:nlanes:width
        v = exp(scores[i, col] - vmax)
        out[i, col] = v
        total += v
    end
    scratch[lane] = total
    @synchronize
    for shift in (16, 8, 4, 2, 1)
        if shift < nlanes && lane <= shift
            scratch[lane] += scratch[lane + shift]
        end
        @synchronize
    end
    total = scratch[1]
    @inbounds for i in lane:nlanes:width
        out[i, col] /= total
    end
end

function accelerator_softmax(a)
    n = size(a, 1)
    # The size limit applies only to this kernel. Longer columns
    # still use all their entries through NNlib's general softmax.
    n > 1024 && return NNlib.softmax(a; dims = 1)
    x = reshape(a, n, :)
    y = similar(x)
    lanes = min(32, nextpow(2, n))
    ordered_softmax!(get_backend(a), lanes)(y, x, n, lanes; ndrange = lanes * size(x, 2))
    return reshape(y, size(a))
end

# The exponential of this large negative score rounds to zero for excluded keys.
masked_softmax(::Val{:default}, score::AbstractGPUArray{Float32}, mask, scale) = accelerator_softmax(ifelse.(
    mask, score ./ scale, -floatmax(Float32)))
token_probabilities(::Val{:default}, logits::AbstractGPUArray{Float32}) = accelerator_softmax(logits)

# NNlib 0.9.62 dispatches dense device arrays to a vendor batched GEMM.
# Where no such method is registered, its generic implementation calls mul!
# on same-device matrix views, one per head. The probe uses dense storage
# because the left operand in a query/key product may be a BatchedTranspose.
function accelerator_batched_mul(a, b, storage)
    @static if isdefined(NNlib, :_batched_gemm!) && isdefined(NNlib, :batched_mul_generic!)
        if !applicable(NNlib._batched_gemm!, typeof(storage), 'N', 'N', 1.0f0,
            storage, storage, 0.0f0, storage)
            result = similar(storage, Float32, size(a, 1), size(b, 2), size(b, 3))
            return NNlib.batched_mul_generic!(result, a, b)
        end
    end
    return NNlib.batched_mul(a, b)
end

# Merging batch and head in the reference materializes transposed keys when
# multiple sequences are present. Preserve its GEMM orientation in that case.
function attention_dots(::Val{:default}, k::AbstractGPUArray{Float32, 3}, q, batchsize)
    kt = batchsize == 1 ? NNlib.batched_transpose(k) : permutedims(k, (2, 1, 3))
    return accelerator_batched_mul(kt, q, k)
end

attention_values(::Val{:default}, v::AbstractGPUArray{Float32, 3}, p) = accelerator_batched_mul(v, p, v)
