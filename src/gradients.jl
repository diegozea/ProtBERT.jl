# Reverse kernels for the shared encoder. See LICENSES/PyTorch-BSD.txt for
# ATen v2.4.1 layer_norm_kernel.cpp, SoftMaxKernel.cpp and SumKernel.cpp.
# These helpers supply the derivatives used in training.jl. For each token, save
# the input, its mean and the reciprocal of its standard deviation with epsilon included.
# We can then reconstruct the normalized values without repeating the original sums.
function norm_step(x, p, epsilon, ::Val{true})
    if size(x, 1) == 1024 && x isa Union{Matrix{Float32}, AbstractGPUArray{Float32, 2}}
        stats = similar(x, 2, size(x, 2))
        y = x isa Matrix ? cpu_layernorm!(similar(x), x, p, epsilon, stats) :
            accelerator_layernorm!(similar(x), x, p, epsilon, nothing, stats)
    else
        mu = mean(x; dims = 1)
        sigma = sqrt.(mean(abs2, x .- mu; dims = 1) .+ epsilon)
        y = ((x .- mu) ./ sigma) .* p.weight .+ p.bias
        stats = vcat(mu, inv.(sigma))
    end
    return y, (; x, stats)
end

# The incoming gradient here and in the GELU and softmax steps is a private
# temporary. CPU and CUDA kernels may reuse it after all reductions have
# finished. Neither the saved forward arrays nor caller seeds are modified.
function norm_gradient!(dy, p, tape)
    mu, r = view(tape.stats, 1:1, :), view(tape.stats, 2:2, :)
    z = (tape.x .- mu) .* r
    dz = dy .* p.weight
    # Every feature helped determine the column's mean and variance. The two averages
    # below account for how changes in those shared quantities affect the other features.
    dx = (dz .- mean(dz; dims = 1) .- z .* mean(z .* dz; dims = 1)) .* r
    return dx, (weight = vec(sum(dy .* z; dims = 2)), bias = vec(sum(dy; dims = 2)))
end

# PyTorch's AVX2 reduction adds the high half first at each step.
@inline function fold_lanes!(lanes)
    n = length(lanes)
    while n > 1
        n >>= 1
        @inbounds for i in 1:n
            lanes[i] += lanes[i + n]
        end
    end
    return lanes[1]
end

# Backward input, scale and shift share one pass. The four partial
# parameter gradients reproduce the reference's four OpenMP partitions,
# independently of the caller's Julia thread count.
function norm_gradient!(dy::Matrix{Float32}, p, tape)
    x, stats = tape.x, tape.stats
    width, n = size(x)
    # For other feature counts, invoke calls the general formula above.
    # An ordinary call with these arrays would call this same method again.
    width == 1024 || return invoke(norm_gradient!, Tuple{Any, Any, Any}, dy, p, tape)
    dx = dy
    dw, db = zeros(Float32, width), zeros(Float32, width)
    w, b = similar(dw), similar(db)
    sx, sy = zeros(Float32, 8), zeros(Float32, 8)
    block = cld(n, REFERENCE_BLAS_THREADS)
    @inbounds for start in 1:block:n
        fill!(w, 0)
        fill!(b, 0)
        for j in start:min(n, start + block - 1)
            mu, r = stats[1, j], stats[2, j]
            fill!(sx, 0)
            fill!(sy, 0)
            for k in 0:8:(width - 1)
                @simd for lane in 1:8
                    i = k + lane
                    v, d, g = x[i, j], dy[i, j], p.weight[i]
                    sx[lane] = fma(d * v, g, sx[lane])
                    sy[lane] = fma(d, g, sy[lane])
                    w[i] = fma(d, fma(r, v, -r * mu), w[i])
                    b[i] += d
                end
            end
            # For this column the corrections for mean and variance can be written as u*x + v.
            # Once the sums are known, one more pass gives every input gradient.
            ds, dbeta = fold_lanes!(sx), fold_lanes!(sy)
            u = fma(dbeta, mu, -ds) * r * r * r / width
            v = fma(-u, mu, -(dbeta * r / width))
            @simd for i in 1:width
                dx[i, j] = fma(u, x[i, j], (r * dy[i, j]) * p.weight[i]) + v
            end
        end
        dw .+= w
        db .+= b
    end
    return dx, (weight = dw, bias = db)
end

# Both forward formulas differentiate the same exact GELU. Reuse the private
# gradient returned by the preceding linear layer or normalization.
function gelu_gradient!(x, dy)
    if x isa Matrix{Float32} && oneDNN_jll.is_available()
        return dnnl_gelu!(dy, x, REFERENCE_BLAS_THREADS, dy)
    end
    @. dy *= 0.5f0 * (1.0f0 + SpecialFunctions.erf(x * 0.70710677f0)) +
             x * (0.3989423f0 * exp(-0.5f0 * x * x))
    return dy
end

# Softmax couples all the entries of a column because their probabilities sum to one.
# Subtract the probability-weighted average gradient before multiplying by each probability.
softmax_gradient!(dy, y) = NNlib.∇softmax(dy, y; dims = 1)

function softmax_gradient!(dy::Array{Float32}, y::Array{Float32})
    size(dy) == size(y) || throw(DimensionMismatch("softmax gradient must match its output"))
    width = size(y, 1)
    g = reshape(dy, width, :)
    p = reshape(y, width, :)
    @inbounds for j in axes(p, 2)
        if width < 16
            total = 0.0f0
            for i in 1:width
                total += g[i, j] * p[i, j]
            end
        else
            @inline term(a, i) = @inbounds fma(g[i, j], p[i, j], a)
            lanes = ntuple(i -> term(0.0f0, i), Val(16))
            total = reduce_lanes(term, +, lanes, width)
        end
        @simd for i in 1:width
            g[i, j] = (g[i, j] - total) * p[i, j]
        end
    end
    return dy
end

"""
    cuda_channel_sum(x; inner=true, contiguous=size(x, 1))

Sum a Float32 CUDA array of shape (positions, channels[, batches]) over
positions and batches, returning a vector. This low-level routine reproduces
the reduction order used by the pinned ATen CUDA kernels. For a strided
reduction, set `inner=false` and pass the contiguous width **before**
permuting to this layout. A different order can affect the final bits.
"""
function cuda_channel_sum end

# The same bias was added at every position. Each position contributes to its gradient,
# so sum across columns. The CPU versions below group those additions to match PyTorch.
bias_gradient(dy) = vec(sum(dy; dims = 2))

# ATen SumKernel.cpp sums blocks of four vectors directly. The remaining
# rows use four independent accumulators which are folded into the first.
function cascade_sum!(scratch, x, rows, columns)
    fill!(scratch, 0)
    step = 1 << max(4, ndigits(columns-1; base = 2) ÷ 4)
    @inbounds for j in 1:columns
        @simd for i in 1:rows
            scratch[i, 1] += x[(j - 1) * rows + i]
        end
        # When a group fills up, carry its sum into the next
        # column of scratch and start a fresh group.
        for k in 1:3
            j % (step^k) == 0 || break
            @simd for i in 1:rows
                scratch[i, k + 1] += scratch[i, k]
                scratch[i, k] = 0.0f0
            end
        end
    end
    @inbounds for k in 2:4
        @simd for i in 1:rows
            scratch[i, 1] += scratch[i, k]
        end
    end
    return view(scratch, :, 1)
end

function four_sums!(scratch, x, width, n)
    block = n ÷ 4
    partial = cascade_sum!(scratch, x, 4width, block)
    @inbounds for j in (4block + 1):n
        @simd for i in 1:width
            partial[i] += x[(j - 1) * width + i]
        end
    end
    @inbounds for k in 1:3
        @simd for i in 1:width
            partial[i] += partial[k * width + i]
        end
    end
    return view(partial, 1:width)
end

function bias_gradient(dy::Matrix{Float32})
    width, n = size(dy)
    if width < 32
        return copy(four_sums!(similar(dy, 4width, 4), dy, width, n))
    end
    return copy(cascade_sum!(similar(dy, width, 4), dy, width, n))
end

# For a single sequence the key gradient has a contiguous token axis.
inner_bias(dy) = vec(sum(dy; dims = 1))
function inner_bias(dy::Matrix{Float32})
    t, width = size(dy)
    lanes = t < 8 ? 1 : 8
    buf = similar(dy, 4lanes, 4)
    bias = similar(dy, width)
    for (j, x) in enumerate(eachcol(dy))
        partial = four_sums!(buf, x, lanes, t ÷ lanes)
        s = 0.0f0
        for k in (t - t % lanes + 1):t
            s += x[k]
        end
        bias[j] = foldl(+, partial; init = s)
    end
    return bias
end

# Dense affine gradients and attention products share the inference BLAS
# provider. Keep both operand orientations explicit for backend selection.
product(::Val{:default}, a, b, ta, tb) = (ta ? transpose(a) : a) * (tb ? transpose(b) : b)
function head_product(::Val{:default}, a, b, ta, tb)
    left = ta ? NNlib.batched_transpose(a) : a
    right = tb ? NNlib.batched_transpose(b) : b
    return a isa AbstractGPUArray ? accelerator_batched_mul(left, right, a) :
           NNlib.batched_mul(left, right)
end

product!(::Nothing, backend, a, b, ta, tb) = product(backend, a, b, ta, tb)
function product!(y::Matrix{Float32}, ::Val{:default}, a, b, ta, tb)
    return LinearAlgebra.mul!(y, ta ? transpose(a) : a, tb ? transpose(b) : b)
end

# Store dW in the same layout as W. When W is row-major, compute dWᵀ
# directly, reversing the operands so no gradient matrix needs repacking.
weight_gradient(dest, backend, weight, dy, x, trans = false) = product!(
    dest, backend, dy, x, trans, true)
weight_gradient(
    ::Nothing, backend, ::LinearAlgebra.Transpose, dy, x, trans = false) = transpose(product(
    backend, x, dy, false, !trans))

# For y = W*x + b, the input gradient is W' * dy and the weight gradient is dy * x'.
# Return the input gradient to the previous layer and keep the others for the optimizer.
function affine_gradient(backend, dy, x, p, dest = nothing)
    dx = product(backend, p.weight, dy, true, false)
    dw = weight_gradient(dest, backend, p.weight, dy, x)
    return dx, (weight = dw, bias = bias_gradient(dy))
end

# For tied weights the decoder also contributes to the input embedding.
function embedding_gradient(table, dx, ids; padding = false)
    values = padding ? ifelse.(reshape(ids, 1, :) .== 1, 0.0f0, dx) : dx
    # Repeated letters read the same column of the table.
    # The + in scatter adds their gradients back into that one column.
    return NNlib.scatter(+, values, vec(ids); dstsize = size(table))
end

function embedding_gradient(table::Matrix{Float32}, dx, ids; padding = false)
    return embedding_gradient!(similar(table), dx, ids; padding)
end

function embedding_gradient!(grad, dx, ids; padding = false)
    fill!(grad, 0.0f0)
    for (j, index) in enumerate(ids)
        padding && index == 1 && continue
        @views grad[:, index] .+= dx[:, j]
    end
    return grad
end

# Cross-entropy uses logits at labeled tokens only. Julia keeps the public
# zero-based vocabulary, including the Transformers ignore index (-100).
function mlm_objective(logits, labels, count)
    # A confident correct prediction has a log probability near zero.
    # The less likely the correct answer, the larger its
    # negative log probability and its contribution to the loss.
    logp = NNlib.logsoftmax(logits; dims = 1)
    target = reshape(labels, 1, :)
    index = reshape(0:(size(logits, 1) - 1), :, 1)
    # Each labeled column has one true entry at the correct letter. An ignored column has
    # none. Divide by the number of answers, so longer padding never dilutes the loss.
    onehot = target .== index
    loss = -sum(ifelse.(onehot, logp, 0.0f0)) / count
    # The derivative for a scored token is its probability vector with
    # one subtracted at the correct answer, scaled by the same count.
    delta = @. ifelse(target == -100, 0.0f0, (exp(logp) - onehot) / count)
    return loss, delta
end

function mlm_objective(logits::Matrix{Float32}, labels, count)
    SLEEF_jll.is_available() ||
        return invoke(mlm_objective, Tuple{Any, Any, Any}, logits, labels, count)
    n = size(logits, 2)
    dlogits = zero(logits)
    partial = zeros(Float32, 8)
    power = max(4, ndigits(n-1; base = 2) ÷ 8)
    mask = (1 << power) - 1
    scale = inv(Float32(count))
    for j in 1:n
        target = labels[j]
        target == -100 && continue
        x = view(logits, :, j)
        dx = view(dlogits, :, j)
        # Subtract the largest score before exponentiating. This leaves probabilities
        # unchanged in exact arithmetic and keeps even a large score from overflowing.
        peak = column_max(x)
        dx .= x
        exp_column!(dx, peak)
        norm = ccall((:Sleef_logf_u10, libsleef), Float32, (Float32,), column_sum(dx))
        partial[1] -= (x[target + 1] - peak) - norm
        for k in 1:7
            (j-1) & (mask << ((k-1)*power)) == 0 || break
            partial[k + 1] += partial[k]
            partial[k] = 0.0f0
        end
        for i in eachindex(x)
            p = sleef_exp((x[i] - peak) - norm)
            dx[i] = fma(p, scale, i == target+1 ? -scale : 0.0f0)
        end
    end
    return foldl(+, partial) / count, dlogits
end
