# One forward owns its scratch. No arrays are retained in the Lux state.
# The shared head split/join implementation copies retained probabilities
# before the next layer starts. Hidden state outputs always own their storage.
struct CUDAWorkspace{M, T, W, S} <: ProtBERT.AbstractEncoderWorkspace
    projection::M
    normalized::M
    intermediate::M
    query::T
    key::T
    scores::T
    scratch::W
    scalars::S
end

function ProtBERT.encoder_workspace(
        ::Val{:default}, x::CuMatrix{Float32}, layer, heads, tokens, batchsize)
    intermediate = similar(x, size(layer.up.weight, 1), size(x, 2))
    head_shape = (size(x, 1) ÷ heads, tokens, heads * batchsize)
    # Q and K are dead after the attention projection, before the feed-forward
    # expansion. Their two disjoint contiguous slices can share its storage.
    # Retained attention probabilities have their own storage throughout.
    n = length(x)
    query, key = if length(intermediate) >= 2n
        (reshape(view(intermediate, 1:n), head_shape),
            reshape(view(intermediate, (n + 1):2n), head_shape))
    else
        (similar(x, head_shape), similar(x, head_shape))
    end
    scores = similar(x, tokens, tokens, heads * batchsize)
    scratch = HAS_CUBLASLT ? similar(x, UInt8, WORKSPACE_BYTES) : nothing
    return CUDAWorkspace(
        similar(x), similar(x), intermediate, query, key, scores, scratch, gemm_scalars())
end

ProtBERT.retain_hidden(::CUDAWorkspace, x) = copy(x)

function ProtBERT.residual(work::CUDAWorkspace, x, update, norm, epsilon)
    # The pretrained width lets one GPU kernel add the old vector x and normalize the result.
    # This saves writing and reading an extra matrix between those steps.
    if size(update, 1) == 1024
        return ProtBERT.accelerator_layernorm!(work.normalized, update, norm, epsilon, x)
    end
    update .+= x
    return ProtBERT.normalize_features(update, norm, epsilon)
end

ProtBERT.affine(work::CUDAWorkspace, x, p) = cuda_affine!(
    work.projection, x, p.weight, p.bias, false, work.scratch)

function ProtBERT.attention_dots(work::CUDAWorkspace, k, q, batchsize)
    batchsize == 1 && return batched_product!(work.scores, 'T', k, q, work.scalars)
    # The projection buffer is free once both heads have been split.
    transposed = reshape(work.projection, size(k, 2), size(k, 1), size(k, 3))
    permutedims!(transposed, k, (2, 1, 3))
    return batched_product!(work.scores, 'N', transposed, q, work.scalars)
end

ProtBERT.attention_values(work::CUDAWorkspace, v, p) = batched_product!(
    work.key, 'N', v, p, work.scalars)

function ProtBERT.feedforward(work::CUDAWorkspace, activation, x, p)
    up = cuda_affine!(work.intermediate, x, p.up.weight, p.up.bias, false, work.scratch)
    up .= ProtBERT.gelu_function(activation).(up)
    return ProtBERT.affine(work, up, p.down)
end

# On NVIDIA GPUs a warp is a group of 32 threads. Each thread, or lane, handles every 32nd
# key for one query. A shuffle lets the lanes exchange their partial results directly.

# One warp owns a column of attention, preserving the 16,8,4,2,1
# reduction order of the generic implementation. Only a lane's own scores
# are overwritten, after the complete warp has computed its maximum.
@inline function warp_reduce(op, x)
    for offset in (16, 8, 4, 2, 1)
        x = op(x, CUDA.shfl_xor_sync(CUDA.FULL_MASK, x, offset))
    end
    return x
end

function masked_columns!(scores, mask, scale, width, columns_per_batch)
    lane = CUDA.threadIdx().x
    column = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().y + CUDA.threadIdx().y
    if column <= size(scores, 2)
        # Each sequence contributes one column per query and head.
        # Recover the sequence number so every head reads the right padding mask.
        batch = div(column - Int32(1), columns_per_batch) + Int32(1)
        peak = -Inf32
        @inbounds for key in lane:Int32(32):width
            v = ifelse(mask[key, batch], scores[key, column] / scale, -floatmax(Float32))
            scores[key, column] = v
            peak = max(peak, v)
        end
        peak = warp_reduce(max, peak)
        total = 0.0f0
        @inbounds for key in lane:Int32(32):width
            v = exp(scores[key, column] - peak)
            scores[key, column] = v
            total += v
        end
        total = warp_reduce(+, total)
        @inbounds for key in lane:Int32(32):width
            scores[key, column] /= total
        end
    end
    return
end

function ProtBERT.masked_softmax(::CUDAWorkspace, scores, mask, scale)
    n, queries, heads, batches = size(scores)
    n > 1024 && return ProtBERT.masked_softmax(Val(:default), scores, mask, scale)
    # Keep keys on the first axis. Flattening the others lets
    # the kernel process four independent columns per block of threads.
    columns = reshape(scores, n, :)
    valid = reshape(mask, n, batches)
    CUDA.@cuda threads=(32, 4) blocks=cld(size(columns, 2), 4) masked_columns!(
        columns, valid, scale, Int32(n), Int32(queries * heads))
    return scores
end
