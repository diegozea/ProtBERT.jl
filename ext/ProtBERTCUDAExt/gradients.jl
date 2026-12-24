# PyTorch v2.4.1 layer_norm_kernel.cu, PersistentSoftmax.cuh, Reduce.cuh
# and Embedding.cu. See LICENSES/PyTorch-BSD.txt. Accumulator order matters
# even for a four-token batch. All arithmetic and intermediate arrays are Float32.

# Materialized multiplication in the original precedes the reduction.
@static if isdefined(CUDA, :mul_rn)
    @inline rounded_product(a, b) = CUDA.mul_rn(a, b)
else
    @inline rounded_product(a, b) = fma(a, b, 0.0f0)
end

# This is the GPU version of the normalization derivative in src/gradients.jl.
# Each token has its own mean and spread. The 128 threads working on
# that token first combine the two sums that all its features need.
function layer_input!(dy, x, weight, stats)
    tid, j = threadIdx().x, blockIdx().x
    lane, warp = mod(tid-1, 32)+1, div(tid-1, 32)+1
    scratch = CuStaticSharedArray(Float32, (4, 2))
    mu, r = @inbounds stats[1, j], stats[2, j]
    s = u = 0.0f0
    @inbounds for k in 1:8
        i = ProtBERT.feature_index(tid, k)
        d = dy[i, j]
        dw = rounded_product(d, weight[i])
        s += dw
        u = fma(dw * (x[i, j] - mu), r, u)
    end
    s, u = warp_reduce(+, s), warp_reduce(+, u)
    if lane == 1
        scratch[warp, 1], scratch[warp, 2] = s, u
    end
    sync_threads()
    s = (scratch[1, 1] + scratch[3, 1]) + (scratch[2, 1] + scratch[4, 1])
    u = (scratch[1, 2] + scratch[3, 2]) + (scratch[2, 2] + scratch[4, 2])
    @inbounds for k in 1:8
        i = ProtBERT.feature_index(tid, k)
        base = (x[i, j] - mu) * r * u
        dy[i, j] = (fma(1024.0f0 * weight[i], dy[i, j], -base) - s) * (r / 1024.0f0)
    end
    return
end

# The learned scale and offset are shared by all tokens.
# For their gradients, keep the feature fixed and sum over tokens instead.
function layer_affine!(dw, db, x, dy, stats, ::Val{large}) where {large}
    i = large ? blockIdx().x : (blockIdx().x-1)*blockDim().x + threadIdx().x
    n = size(x, 2)
    a = b = 0.0f0
    # Long inputs use a warp per feature, with eight columns per lane.
    first = large ? 8*(threadIdx().x-1)+1 : 1
    @inbounds for start in first:(large ? 256 : n):n
        for j in start:(large ? min(n, start + 7) : n)
            a = fma(dy[i, j] * (x[i, j] - stats[1, j]), stats[2, j], a)
            b += dy[i, j]
        end
    end
    if large
        a, b = warp_reduce(+, a), warp_reduce(+, b)
        threadIdx().x == 1 || return
    end
    @inbounds dw[i], db[i] = a, b
    return
end

function ProtBERT.norm_gradient!(dy::CuMatrix{Float32}, p, tape)
    x, stats = tape.x, tape.stats
    size(x, 1) == 1024 || return invoke(ProtBERT.norm_gradient!, Tuple{Any, Any, Any}, dy, p, tape)
    weight, bias = similar(p.weight), similar(p.bias)
    if size(x, 2) < 128
        @cuda threads=128 blocks=8 layer_affine!(weight, bias, x, dy, stats, Val(false))
    else
        @cuda threads=32 blocks=1024 layer_affine!(weight, bias, x, dy, stats, Val(true))
    end
    # Only now can layer_input! overwrite dy.
    # The weight and bias gradients needed the original values.
    @cuda threads=128 blocks=size(x, 2) layer_input!(dy, x, p.weight, stats)
    return dy, (; weight, bias)
end

function softmax_back!(dy, y)
    lane = threadIdx().x
    j = (blockIdx().x-1)*blockDim().y + threadIdx().y
    if j <= size(y, 2)
        total = 0.0f0
        @inbounds for i in lane:32:size(y, 1)
            total += rounded_product(dy[i, j], y[i, j])
        end
        total = warp_reduce(+, total)
        @inbounds for i in lane:32:size(y, 1)
            dy[i, j] = fma(-y[i, j], total, dy[i, j] * y[i, j])
        end
    end
    return
end

function ProtBERT.softmax_gradient!(dy::CuArray{Float32, 3}, y::CuArray{Float32, 3})
    n = size(y, 1)
    @cuda threads=(32, 4) blocks=cld(length(y)÷n, 4) softmax_back!(
        reshape(dy, n, :), reshape(y, n, :))
    return dy
end

# One group of 32 threads handles one token. There are 30 vocabulary entries, so the two
# spare threads use a score of negative infinity and contribute zero probability.
function logloss!(losses, dx, logits, targets, scale)
    lane = threadIdx().x
    j = (blockIdx().x-1)*blockDim().y + threadIdx().y
    if j <= size(logits, 2)
        active = lane <= size(logits, 1)
        v = active ? @inbounds(logits[lane, j]) : -Inf32
        centered = v - warp_reduce(max, v)
        logp = centered - log(warp_reduce(+, exp(centered)))
        if active
            target = @inbounds targets[j]
            # The thread for the correct letter writes the loss. For an ignored target (-100)
            # no thread matches, leaving the loss and all gradients for this token at zero.
            hit = target + 1 == lane
            if hit
                @inbounds losses[j] = -logp
            end
            @inbounds dx[lane, j] = ifelse(target == -100, 0.0f0,
                fma(exp(logp), scale, ifelse(hit, -scale, 0.0f0)))
        end
    end
    return
end

function ProtBERT.mlm_objective(logits::CuMatrix{Float32}, labels, count)
    size(logits, 1) <= 32 ||
        return invoke(ProtBERT.mlm_objective, Tuple{Any, Any, Any}, logits, labels, count)
    dx = similar(logits)
    losses = CUDA.zeros(Float32, size(logits, 2))
    @cuda threads=(32, 4) blocks=cld(length(losses), 4) logloss!(
        losses,
        dx,
        logits,
        labels,
        inv(Float32(count))
    )
    # ATen reduces NLL over 32 lanes, then sums lane results sequentially.
    loss = zeros(Float32, 32)
    for (i, v) in enumerate(Array(losses))
        loss[mod1(i, 32)] += v
    end
    return foldl(+, loss) / count, dx
end

# Bias gradients have either a contiguous token axis (single-sequence
# keys) or a contiguous feature axis (all other projections).
ProtBERT.inner_bias(a::CuMatrix{Float32}) = ProtBERT.cuda_channel_sum(a)
function ProtBERT.bias_gradient(a::CuMatrix{Float32})
    return ProtBERT.cuda_channel_sum(reshape(a, 1, size(a)...); inner = false, contiguous = size(a, 1))
end

# The small-batch embedding kernel combines repeated indices in groups of
# 32 before accumulating the next group. One work item owns a feature.
function gather_back!(dst, dx, ids, padding)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    i > size(dx, 1) && return
    @inbounds for start in 1:32:length(ids)
        stop = min(start + 31, length(ids))
        for j in start:stop
            k = ids[j]
            padding && k == 1 && continue
            # Only the first occurrence of an ID in this group collects its repeats. Otherwise
            # two copies of a letter would each add the same gradient to the embedding table.
            leader = true
            for prev in start:(j - 1)
                ids[prev] == k && (leader = false)
            end
            leader || continue
            v = dx[i, j]
            for next in (j + 1):stop
                ids[next] == k && (v += dx[i, next])
            end
            dst[i, k] += v
        end
    end
    return
end

function ProtBERT.embedding_gradient(table::CuMatrix{Float32}, dx, ids; padding = false)
    dst = CUDA.zeros(Float32, size(table))
    @cuda threads=128 blocks=cld(size(dx, 1), 128) gather_back!(dst, dx, ids, padding)
    return dst
end
