include("cpu_math.jl")

# In Lux the layer describes the calculation. The caller supplies the learned arrays (ps)
# and any state carried between calls (st). This lets two checkpoints use the same code. The
# type parameters F, K and G let Julia specialize it for the chosen files and math routines.
struct BertEncoder{F, K, G} <: LuxCore.AbstractLuxLayer
    files::F
    heads::Int
    epsilon::Float32
    backend::K
    activation::G
end
BertEncoder(f, h, e, backend) = BertEncoder(f, h, e, backend, Val(:native))
BertEncoder(f, h, e) = BertEncoder(f, h, e, Val(:default))
function LuxCore.initialparameters(rng::AbstractRNG, model::BertEncoder)
    # Lux.setup asks this method for the weights. Julia selects it for a model with
    # checkpoint files. For training from scratch it selects the BertInit method below.
    hasproperty(model.files, :native_file) &&
        return load_parameters(model.files.native_file, model.files)
    return load_parameters(model.files)
end

# The Lux default would initialize or reload 1.68 GB just to count parameters.
# Walk the same shape specification as the loader, counting tied arrays once.
function LuxCore.parameterlength(model::BertEncoder)
    total = Ref(0)
    function count_shape(_src, _dst, shape; transpose_table = false)
        total[] += prod(shape)
        return nothing
    end
    _parameter_tree(count_shape, model.files.config)
    return total[]
end

# Fresh initialization is explicit. A pretrained layer still reloads its
# verified checkpoint on Lux.setup, and never falls back to random arrays.
struct BertInit{C}
    config::C
end

"""
    BertEncoder(; hidden_size=1024, num_hidden_layers=30, num_attention_heads=16,
        intermediate_size=4hidden_size, cpu_math=:default)

Create a Lux layer for training from scratch. `Lux.setup(rng, model)` uses
Float32 normal weights (σ = 0.02), unit normalization scales, zero biases and
a zero padding column. The decoder shares the word table. Smaller dimensions
are useful for tests and experiments and cannot load a published checkpoint.
Use [`load_pretrained`](@ref) to fine-tune the original parameters.
"""
function BertEncoder(; hidden_size::Int = 1024, num_hidden_layers::Int = 30,
        num_attention_heads::Int = 16, intermediate_size::Int = 4hidden_size, cpu_math = :default)
    all(>(0), (hidden_size, num_attention_heads, intermediate_size)) &&
    hidden_size % num_attention_heads == 0 ||
        throw(ArgumentError("positive widths and an integral attention head size are required"))
    1 <= num_hidden_layers <= 30 || throw(ArgumentError("expected 1 to 30 encoder layers"))
    cpu_math in (nothing, :auto) &&
        throw(ArgumentError("automatic verification requires pretrained weights"))
    config = (; hidden_size, num_hidden_layers, num_attention_heads, intermediate_size,
        max_position_embeddings = 40000, type_vocab_size = 2, vocab_size = length(VOCAB))
    return BertEncoder(BertInit(config), num_attention_heads, 1.0f-12, cpu_profile(cpu_math, :cpu))
end

function LuxCore.initialparameters(rng::AbstractRNG, model::BertEncoder{<:BertInit})
    # A new model starts with zero offsets, unit normalization scales and small random
    # weights. It has exactly the same arrangement of arrays as a loaded model.
    function initialize(_src, name, shape; transpose_table = false)
        endswith(name, ".bias") && return zeros(Float32, shape)
        length(shape) == 1 && return ones(Float32, shape)
        x = randn(rng, Float32, transpose_table ? reverse(shape) : shape)
        x .*= 0.02f0
        return x
    end
    ps = _parameter_tree(initialize, model.files.config)
    # Column 1 represents padding. It starts as a vector of zeroes.
    fill!(view(ps.embedding.word, :, 1), 0.0f0)
    return ps
end

# Internally flatten (token,batch) only across token-independent operations.
# Each column of x is one token's feature vector. Multiplying by
# the weight matrix and adding the same bias to every column is called
# an affine transformation. Julia's .+ repeats the bias across columns.
dense(x, p) = p.weight * x .+ p.bias
dense(x::Matrix{Float32}, p) = cpu_gemm(x, p.weight, p.bias)
affine(::Val{:default}, x, p) = dense(x, p)
decode(::Val{:default}, x, ps) = transpose(ps.embedding.word) * x .+ ps.mlm.bias
decode(::Val{:default}, x::Matrix{Float32}, ps) = cpu_gemm(x, transpose(ps.embedding.word), ps.mlm.bias)

# Layer normalization puts the features of each token on a common scale. Compute the mean
# and variance down each column, then apply a learned scale and offset per feature.
# The small epsilon keeps the division defined even for a constant column.
function normalize_features(x, p, epsilon)
    centered = x .- mean(x; dims = 1)
    variance = mean(abs2, centered; dims = 1)
    return (centered ./ sqrt.(variance .+ epsilon)) .* p.weight .+ p.bias
end

# Adapted from PyTorch v2.4.1 aten/src/ATen/native/cpu/moments_utils.h and
# layer_norm_kernel.cpp (LICENSES/PyTorch-BSD.txt). Its CPU LayerNorm dispatch
# uses AVX2, including on the AVX512 reference host. Each lane accumulates
# 16 observations; the reduction then combines chunks and finally lanes.
const MOMENT_RATIOS = ntuple(i -> inv(Float32(i)), 16)
# Welford's method updates a running mean and a sum of squared deviations as new values
# arrive. Combining these small groups in a fixed order also fixes where Float32 rounds.
@inline function welford_step(x, offset, ratio, (means, moments))
    values = ntuple(i -> @inbounds(x[offset + i]), Val(8))
    delta = values .- means
    updated = fma.(delta, ratio, means)
    return updated, fma.(delta, values .- updated, moments)
end

@inline function merge_moments((left, mleft), (right, mright), count)
    delta = right .- left
    means = fma.(0.5f0, delta, left)
    moments = mleft .+ fma.((delta .* delta) .* 0.5f0, count, mright)
    return means, moments
end

# Keep eight independent chunks in fixed-size tuples so LLVM can interleave
# their Welford updates. The order within a lane and the merge tree matter.
@inline function column_moments(x, column)
    zeros8 = ntuple(_ -> 0.0f0, Val(8))
    chunks = ntuple(_ -> (zeros8, zeros8), Val(8))
    for step in 1:16
        offset = 1024 * (column - 1) + 8 * (step - 1)
        ratio = MOMENT_RATIOS[step]
        chunks = let previous = chunks
            ntuple(i -> welford_step(x, offset + 128 * (i - 1), ratio, previous[i]), Val(8))
        end
    end
    pairs = let previous = chunks
        ntuple(i -> merge_moments(previous[2i - 1], previous[2i], 16.0f0), Val(4))
    end
    halves = ntuple(i -> merge_moments(pairs[2i - 1], pairs[2i], 32.0f0), Val(2))
    return merge_moments(halves[1], halves[2], 64.0f0)
end

function cpu_layernorm!(output::Matrix{Float32}, x::Matrix{Float32}, p, epsilon, stats = nothing)
    width, columns = size(x)
    size(output) == size(x) || throw(DimensionMismatch("LayerNorm input and output sizes differ"))
    width == 1024 || return copyto!(output, normalize_features(x, p, epsilon))
    length(p.weight) == width == length(p.bias) ||
        throw(DimensionMismatch("LayerNorm requires one weight and bias per feature"))
    @inbounds for column in 1:columns
        means, moments = column_moments(x, column)
        mu = 0.0f0
        moment = 0.0f0
        for lane in 1:8
            ratio = MOMENT_RATIOS[lane]
            delta = means[lane] - mu
            mu = fma(delta, ratio, mu)
            moment += fma((delta * delta) * ratio, Float32((lane - 1) * 128), moments[lane])
        end
        rstd = inv(sqrt(moment / width + epsilon))
        if !isnothing(stats)
            stats[1, column] = mu
            stats[2, column] = rstd
        end
        @simd for i in 1:width
            output[i, column] = fma((x[i, column] - mu) * rstd, p.weight[i], p.bias[i])
        end
    end
    return output
end

cpu_layernorm(x, p, epsilon) = cpu_layernorm!(similar(x), x, p, epsilon)
layernorm(x, p, epsilon) = normalize_features(x, p, epsilon)
layernorm(x::Matrix{Float32}, p, epsilon) = cpu_layernorm(x, p, epsilon)

# GELU is a smooth way to pass through large positive values and suppress large negative ones.
# This nonlinear step lets two successive matrix multiplications learn a richer function.
# PyTorch multiplies by a once-rounded reciprocal. NNlib divides by √2.
# Both use the device's own erf implementation, including in CUDA broadcasts.
torch_gelu(x::Float32) = (0.5f0 * x) * (1.0f0 + SpecialFunctions.erf(x * Float32(sqrt(0.5))))
gelu_function(::Val{:native}) = NNlib.gelu_erf
gelu_function(::Val{:pytorch}) = torch_gelu
activate(profile, x) = gelu_function(profile).(x)
activate(x) = activate(Val(:native), x)

function activate(::Val{:native}, x::Matrix{Float32})
    return oneDNN_jll.is_available() ? dnnl_gelu(x) : torch_gelu.(x)
end

# A Val selects whether the caller needs activations for a reverse pass.
# Without recording, the compiler drops all saved values and uses the
# inference workspace. The MLM decoder shares the input embedding matrix.

# The masked language model (MLM) gives each possible token a raw score called a logit.
# For "M [MASK] G" the scores at the middle residue tell us which letters fit there.
# In full training, reading and predicting letters both update the same table.
function mlm_logits(x, ps, epsilon, backend = Val(:default), activation = Val(:native),
        record::Val{R} = Val(false)) where {R}
    z = affine(backend, x, ps.mlm.transform)
    h, norm = norm_step(activate(activation, z), ps.mlm.norm, epsilon, record)
    y = decode(backend, h, ps)
    return R ? (y, (; x, z, h, norm)) : y
end

norm_step(x, p, epsilon, ::Val{false}) = layernorm(x, p, epsilon), nothing

# Attention lets each position decide how much information to take from every
# position in its sequence. A head does this with its own group of features.
# The pretrained models split 1024 features into 16 groups of 64.
# Here the last axis groups independent calculations, one per head and sequence.
function split_heads(x, heads, tokens, batchsize)
    depth = size(x, 1) ÷ heads
    x4 = reshape(x, depth, heads, tokens, batchsize)
    return reshape(permutedims(x4, (1, 3, 2, 4)), depth, tokens, :)
end

attention_dots(::Val{:default}, k, q) = NNlib.batched_mul(NNlib.batched_transpose(k), q)
attention_values(::Val{:default}, v, p) = NNlib.batched_mul(v, p)
attention_dots(backend, k, q, batchsize) = attention_dots(backend, k, q)
masked_softmax(::Val{:default}, scores, mask, scale) = NNlib.softmax(ifelse.(mask, scores ./ scale, -Inf32); dims = 1)
token_probabilities(::Val{:default}, logits) = NNlib.softmax(logits; dims = 1)

include("accelerator_math.jl")

function project_heads(backend, x, p, ::Val{N}, heads, tokens, batchsize) where {N}
    return split_heads(affine(backend, x, getproperty(p, N)), heads, tokens, batchsize)
end

function join_heads(backend, context, heads, tokens, batchsize)
    return permutedims(reshape(context, :, tokens, heads, batchsize), (1, 3, 2, 4))
end

function attention_probabilities(x, p, key_mask, heads, tokens, batchsize, backend = Val(:default),
        ::Val{R} = Val(false)) where {R}
    # Each token makes a query describing what it is looking for and a key
    # describing what it offers. Their dot product measures the match.
    # A token can match itself or any token to its left or right.
    q = project_heads(backend, x, p, Val(:query), heads, tokens, batchsize)
    k = project_heads(backend, x, p, Val(:key), heads, tokens, batchsize)
    # Each column holds the distribution over keys for one query.
    dots = attention_dots(backend, k, q, batchsize)
    scores = reshape(dots, tokens, tokens, heads, batchsize)
    # Divide by the square root of the head width to keep large dot products
    # from dominating. Softmax turns each column into weights that sum to one.
    # A false key_mask entry gets zero weight. A [MASK] token is still a visible key.
    prob = masked_softmax(backend, scores, key_mask, sqrt(Float32(size(k, 1))))
    return R ? (prob, q, k) : prob
end

hidden_activation(backend, activation, x) = activate(activation, x)

# Attention mixes information across positions. This step works on each position separately.
# In the pretrained model it expands 1024 features to 4096, applies GELU and returns to 1024.
function feedforward(backend, activation, x, p, ::Val{R} = Val(false)) where {R}
    up = affine(backend, x, p.up)
    h = hidden_activation(backend, activation, up)
    y = affine(backend, h, p.down)
    return R ? (y, (; up, h)) : y
end

# An affine output is a private temporary in both modes. Keep the pure
# broadcast fallback for arrays used by tracing backends.
residual_sum!(update, x) = x .+ update
residual_sum!(update::Matrix{Float32}, x::Matrix{Float32}) = (update .+= x)
residual(work, x, update, norm, epsilon) = layernorm(residual_sum!(update, x), norm, epsilon)

function encoder_block(
        x,
        p,
        key_mask,
        heads,
        tokens,
        batchsize,
        epsilon,
        backend = Val(:default),
        activation = Val(:native),
        record::Val{R} = Val(false)
) where {R}
    scores = attention_probabilities(x, p, key_mask, heads, tokens, batchsize, backend, record)
    prob = R ? first(scores) : scores
    # A value is the information a token contributes. For each query,
    # multiply every value by its attention weight and sum over keys.
    # Then combine the heads back into one token vector.
    v = project_heads(backend, x, p, Val(:value), heads, tokens, batchsize)
    context = attention_values(backend, v, reshape(prob, tokens, tokens, :))
    joined = join_heads(backend, context, heads, tokens, batchsize)
    a = affine(backend, reshape(joined, size(x)), p.out)
    # BERT adds each proposed change to its input, then normalizes the sum.
    # This shortcut is called a residual connection. There are two per
    # block, one for attention and one for the feed-forward calculation.
    mid, attnorm = residual_step(backend, x, a, p.attnorm, epsilon, record)
    ff = R ? feedforward(backend, activation, mid, p, record) :
         feedforward(backend, activation, mid, p)
    out = R ? first(ff) : ff
    y, ffnorm = residual_step(backend, mid, out, p.ffnorm, epsilon, record)
    R || return y, prob
    return y, (; x, prob, q = scores[2], k = scores[3], v, joined, mid, attnorm, ff = ff[2], ffnorm)
end

function residual_step(backend, x, update, norm, epsilon, ::Val{false})
    return residual(backend, x, update, norm, epsilon), nothing
end
function residual_step(backend, x, update, norm, epsilon, record::Val{true})
    return norm_step(residual_sum!(update, x), norm, epsilon, record)
end

function embedding_sum(words, segments, positions, input)
    # An embedding table stores a learned vector in each column.
    # The gather calls select vectors for the token, its segment and its position.
    # Adding them gives a starting vector that includes both identity and order.
    word = NNlib.gather(words, input.ids)
    segment = NNlib.gather(segments, input.segments)
    position = NNlib.gather(positions, input.positions)
    return reshape(word .+ segment .+ position, size(words, 1), :)
end

function input_embeddings(input, e, epsilon)
    return layernorm(embedding_sum(e.word, e.segment, e.position, input), e.norm, epsilon)
end
# Attention of layer k depends on the output of layer k-1 and on k's Q and K.
function selected_attention(m, input, ps, layer)
    tokens, batchsize = size(input.ids)
    key_mask = reshape(input.mask, tokens, 1, 1, batchsize)
    x = input_embeddings(input, ps.embedding, m.epsilon)
    work = encoder_workspace(m.backend, x, first(ps.layers), m.heads, tokens, batchsize)
    for i in 1:(layer - 1)
        x, _ = encoder_block(
            x,
            ps.layers[i],
            key_mask,
            m.heads,
            tokens,
            batchsize,
            m.epsilon,
            work,
            m.activation
        )
    end
    # Once we have the attention weights, we can skip the rest of this block.
    # Move the head axis first so result[h, i, j, b] tells us
    # how much position i reads from j in head h of sequence b.
    prob = attention_probabilities(x, ps.layers[layer], key_mask, m.heads, tokens, batchsize, work)
    return permutedims(prob, (3, 2, 1, 4))
end

# One concrete result type even when MLM logits are selected at run time.
# Some accelerator backends return wrappers for reshapes, so specialize the
# constructor only for backends with matching hidden and decoder storage.
const Encoding{H, A} = @NamedTuple{
    last_hidden_state::H,
    hidden_states::Dict{Int, H},
    attentions::Dict{Int, A},
    logits::Union{Nothing, H}
}
const CPUEncoding = Encoding{Array{Float32, 3}, Array{Float32, 4}}
encoder_output(last_hidden_state, hidden_states, attentions, logits) = (;
    last_hidden_state, hidden_states, attentions, logits)
encoder_output(last::Array{Float32, 3}, hidden, att, logits) = CPUEncoding((
    last, hidden, att, logits))

# Both execution modes use the same encoder loop. During inference work
# buffers may be overwritten. Training saves each block's inputs for reverse.
function encoder_features(m, input, ps, record::Val{R}) where {R}
    if m.files isa BertInit
        n = length(ps.layers)
        all(<=(n), input.hidden) && all(<=(n), input.attention) ||
            throw(ArgumentError("requested a layer outside this $n-layer encoder"))
    end
    tokens, batchsize = size(input.ids)
    # Follow one "MAG" through a pretrained model. Adding [CLS] and [SEP] gives 5 tokens.
    # The columns of x hold 1024 numbers each. Each of the 30 blocks updates those numbers
    # while keeping all 5 columns in the same order.
    e = ps.embedding
    z = embedding_sum(e.word, e.segment, e.position, input)
    x, norm = norm_step(z, e.norm, m.epsilon, record)
    shaped(x) = reshape(x, size(x, 1), tokens, batchsize)
    hidden = Dict{Int, typeof(shaped(x))}()
    # A hidden state is the collection of token vectors at a given step.
    # Layer zero is the normalized input, before any token has seen its neighbors.
    0 in input.hidden && (hidden[0] = shaped(x))
    # Head × query × key × batch is the public attention order.
    # permutedims materializes backend storage, while reshape can produce a view.
    att = Dict{Int, typeof(similar(x, 0, 0, 0, 0))}()
    # The mask varies by key and sequence. The two axes of length one let Julia reuse it
    # for every query and every head. A padded query can still produce a nonzero output.
    key_mask = reshape(input.mask, tokens, 1, 1, batchsize)
    layers = nothing
    work = R ? m.backend :
           encoder_workspace(m.backend, x, first(ps.layers), m.heads, tokens, batchsize)
    for (i, p) in enumerate(ps.layers)
        x, block = encoder_block(
            x, p, key_mask, m.heads, tokens, batchsize, m.epsilon, work, m.activation, record)
        # R is true when training needs a record of each block. A prediction only keeps
        # the layers explicitly requested by the caller, plus the final token vectors.
        if R
            i == 1 && (layers = Vector{typeof(block)}(undef, length(ps.layers)))
            layers[i] = block
        end
        if i in input.attention
            probs = R ? block.prob : block
            att[i] = permutedims(probs, (3, 2, 1, 4))
        end
        if i in input.hidden
            # Later blocks may reuse the same memory. Keep an independent
            # result if the caller asked to see an earlier block.
            saved = i == length(ps.layers) ? x : retain_hidden(work, x)
            hidden[i] = shaped(saved)
        end
    end
    body = R ? (; norm, layers = something(layers)) : nothing
    return x, hidden, att, body
end

function bert_forward(m, input, ps, record::Val, record_head::Val{H} = record) where {H}
    tokens, batchsize = size(input.ids)
    x, hidden, att, body = encoder_features(m, input, ps, record)
    # The output head turns each vector into 30 vocabulary scores. For a single "MAG"
    # with A hidden, logits[:, 3, 1] scores the missing letter. Column 1 holds [CLS].
    # Skip this step when the caller only wants vectors or attention.
    head = nothing
    logits = if input.logits
        # The decoder reads the same parameter as the word lookup.
        decoded = mlm_logits(x, ps, m.epsilon, m.backend, m.activation, record_head)
        H && (head = last(decoded))
        reshape(H ? first(decoded) : decoded, :, tokens, batchsize)
    end
    y = encoder_output(reshape(x, :, tokens, batchsize), hidden, att, logits)
    return y, (; body, head)
end

# This makes an encoder callable with the usual Lux interface. Layer normalization
# uses the current input alone, so there are no running statistics to update in st.
function (m::BertEncoder)(input, ps, st)
    y, _ = bert_forward(m, input, ps, Val(false))
    return y, st
end

function check_layers(layers, domain)
    return map(Tuple(layers)) do i
        i isa Integer && !(i isa Bool) && i in domain ||
            throw(ArgumentError("layer outside $domain"))
        Int(i)
    end
end

"""
    inference_input(batch::TokenBatch; device=:cpu, hidden_layers=(),
        attention_layers=(), logits=false)

Prepare a token batch for `model(inputs, parameters, state)` on the selected
device. Supply the original zero-based IDs from [`tokenize`](@ref). This step
converts them to Julia array indices.
"""
Base.@constprop :aggressive function inference_input(
        batch::TokenBatch;
        device = :cpu,
        hidden_layers = (),
        attention_layers = (),
        logits = false
)
    check_batch(batch)
    hs = check_layers(hidden_layers, 0:30)
    att = check_layers(attention_layers, 1:30)
    move = device === :cpu ? identity : device_transfer(device)
    # This is the single conversion from checkpoint IDs to Julia column indices.
    # The Boolean mask is already in the right form and needs no offset.
    return (; ids = move(batch.input_ids .+ Int32(1)), mask = move(batch.attention_mask),
        positions = move(batch.position_ids .+ Int32(1)), segments = move(batch.token_type_ids .+
                                                                          Int32(1)),
        hidden = hs, attention = att, logits = Bool(logits))
end
