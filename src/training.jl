# Training asks how to change the weights so the model assigns higher probability
# to the hidden letters. First run the model and measure its error (the loss).
# Then work backward to find how each weight affects that loss (its gradient).
# An optimizer uses the gradients to change the weights in a separate step.

import ChainRulesCore as CRC

"""
    MLMBatch

A prepared masked-language-model batch with device inputs, a vector of
token labels and the number of labeled positions. Construct it with
[`training_batch`](@ref).
"""
struct MLMBatch{I, L}
    input::I
    labels::L
    count::Int
end

"""
    training_batch(sequences; masked_positions, device=:cpu)
    training_batch(tokens::TokenBatch, labels; device=:cpu)

Prepare a single or padded masked-LM batch. Supply one-based residue positions
as for [`tokenize`](@ref). Their unmasked token IDs are the labels. Alternatively
pass pre-corrupted tokens and a token × batch matrix of zero-based targets,
using -100 to ignore a token. Only residues can carry targets.
"""
function training_batch(sequences; masked_positions, device = :cpu)
    # For "MAG" with position 2 hidden, the input is M [MASK] G and the answer is A.
    # Tokenize both versions so we can take the correct ID from the original.
    # A label of -100 tells the loss to ignore that position.
    original = tokenize(sequences)
    masked = tokenize(sequences; masked_positions)
    labels = ifelse.(masked.input_ids .== 4, original.input_ids, Int32(-100))
    return training_batch(masked, labels; device)
end

function training_batch(tokens::TokenBatch, labels::AbstractMatrix{<:Integer}; device = :cpu)
    size(labels) == size(tokens.input_ids) || throw(DimensionMismatch("invalid MLM label shape"))
    input = inference_input(tokens; device, logits = true)
    # Flatten labels in the same order as the model's output columns, one
    # whole sequence at a time. Labels keep the checkpoint's zero-based IDs.
    y = vec(Array(labels))
    all(t -> t == -100 || 0 <= t < length(VOCAB), y) ||
        throw(ArgumentError("MLM labels must be -100 or zero-based vocabulary IDs"))
    any((y .!= -100) .& (vec(tokens.residue_map) .== 0)) &&
        throw(ArgumentError("special tokens and padding cannot be MLM targets"))
    n = count(!=(-100), y)
    n > 0 || throw(ArgumentError("each MLM batch needs at least one target"))
    return MLMBatch(input, device_transfer(device)(Int32.(y)), n)
end

# The same layer functions drive inference and training. A frozen prefix uses
# the normal inference workspace. A differentiable block keeps its inputs
# instead, including the pre-normalization values and attention probabilities.
function mlm_forward(m, ps, data, ::Val{scope}) where {scope}
    scope in (:all, :head) || throw(ArgumentError("scope must be :all or :head"))
    # The tape stores numbers we need when working backward.
    # Here :head means the final step that predicts letters.
    # Training just that part leaves the encoder and the shared word table fixed.
    y, tape = bert_forward(m, data.input, ps, Val(scope === :all), Val(true))
    logits = reshape(something(y.logits), :, length(data.input.ids))
    loss, delta = mlm_objective(logits, data.labels, data.count)
    return (; loss, logits, delta, head = something(tape.head), body = tape.body)
end

# Reverse the head permutation without averaging or cropping.
function unhead(backend, a, heads, t, b)
    return reshape(join_heads(backend, a, heads, t, b), :, t*b)
end

query_gradient(backend, k, ds, b) = head_product(backend, k, ds, false, false)
function query_gradient(backend, k::AbstractGPUArray, ds, b)
    b == 1 && return head_product(backend, k, ds, false, false)
    return head_product(backend, permutedims(k, (2, 1, 3)), ds, true, false)
end

"""
    GradientWorkspace(parameters)

Allocate reusable CPU storage for the large matrix gradients of one encoder.
Use this only with [`loss_and_gradient!`](@ref). Each workspace belongs to
one training loop. Its next use overwrites the preceding matrix gradients.
The ordinary differentiable loss always allocates independent gradients.
"""
struct GradientWorkspace{L}
    position::Matrix{Float32}
    layers::L

    function GradientWorkspace(ps)
        ps.embedding.position isa Matrix{Float32} ||
            throw(ArgumentError("GradientWorkspace requires CPU Float32 parameters"))
        layers = map(ps.layers) do block
            map(p -> p.weight isa Matrix ? similar(p.weight) : nothing, block)
        end
        return new{typeof(layers)}(similar(ps.embedding.position), layers)
    end
end

gradient_store(::Nothing, name) = nothing
gradient_store(layer, name) = getproperty(layer, name)

# Work backward through the two parts of one encoder block. Names beginning with d
# stand for gradients, so dy tells us how the loss changes with this block's output y.
function block_gradient(m, p, tape, dy, storage, attention, input_seed)
    backend = m.backend
    t, _, h, b = size(tape.prob)
    skip, ffnorm = norm_gradient!(dy, p.ffnorm, tape.ffnorm)
    dh, down = affine_gradient(backend, skip, tape.ff.h, p.down, gradient_store(storage, :down))
    dz = gelu_gradient!(tape.ff.up, dh)
    update, up = affine_gradient(backend, dz, tape.mid, p.up, gradient_store(storage, :up))
    # The earlier vector reached the sum along two paths, directly and
    # through the feed-forward layers. Add the gradients from both paths.
    skip .+= update
    grad, attnorm = norm_gradient!(skip, p.attnorm, tape.attnorm)
    djoined, out = affine_gradient(
        backend, grad, reshape(tape.joined, size(grad)), p.out, gradient_store(storage, :out))
    dc = split_heads(djoined, h, t, b)
    weights = reshape(tape.prob, t, t, :)
    # The forward step formed a weighted sum of values. Find how changes
    # in the values (dv) and their attention weights (dp) affect the loss.
    # A loss that reads attention directly also contributes to dp.
    dv = head_product(backend, dc, weights, false, true)
    dp = head_product(backend, tape.v, dc, true, false)
    if !isnothing(attention)
        # Public attention order is head, query, key, batch.
        dp .+= reshape(permutedims(attention, (3, 2, 1, 4)), size(dp))
    end
    # Work back through softmax and the same scaling used in attention_probabilities
    # before splitting the gradient between queries and keys.
    ds = softmax_gradient!(dp, weights)
    ds ./= sqrt(Float32(size(tape.k, 1)))
    # Padded batches materialize the transposed key in attention_dots.
    dq = query_gradient(backend, tape.k, ds, b)
    # A direct gradient on this block's input precedes the residual, then
    # V, K and Q in PyTorch's accumulation order. Preserve this order when
    # a loss includes selected intermediate states as well as the final one.
    isnothing(input_seed) || (grad .+= reshape(input_seed, size(grad)))
    function projection(d, name)
        dx, g = affine_gradient(
            backend,
            unhead(backend, d, h, t, b),
            tape.x,
            getproperty(p, name),
            gradient_store(storage, name)
        )
        grad .+= dx
        return g
    end
    value = projection(dv, :value)
    if b == 1
        dk = reshape(head_product(backend, ds, tape.q, false, true), t, :)
        grad .+= product(backend, p.key.weight, dk, true, true)
        key = (
            weight = weight_gradient(
                gradient_store(storage, :key), backend, p.key.weight, dk, tape.x, true),
            bias = inner_bias(dk)
        )
    else
        key = projection(head_product(backend, tape.q, ds, false, true), :key)
    end
    query = projection(dq, :query)
    return grad, (; query, key, value, out, attnorm, up, down, ffnorm)
end

# Selected hidden and attention values are returned in dictionaries. The
# reverse pass needs entries only for outputs actually used in the loss.
layer_seed(::Nothing, i) = nothing
layer_seed(d, i) = optional_seed(get(d, i, nothing))
function optional_seed(x)
    seed = CRC.unthunk(x)
    return seed isa CRC.AbstractZero ? nothing : seed
end

function bert_gradient(m, ps, input, tape, dy, workspace = nothing,
        last_hidden = nothing, hidden = nothing, attentions = nothing)
    head, body = tape.head, tape.body
    if isnothing(dy)
        # A custom loss on the encoder alone leaves the MLM head unused.
        dx = zero(first(body.layers).x)
        decoder = nothing
        mlm = CRC.ZeroTangent()
    else
        bias = bias_gradient(dy)
        dh = product(m.backend, ps.embedding.word, dy, false, false)
        da, norm = norm_gradient!(dh, ps.mlm.norm, head.norm)
        dz = gelu_gradient!(head.z, da)
        dx, transform = affine_gradient(m.backend, dz, head.x, ps.mlm.transform)
        mlm = (; transform, norm, bias)
        isnothing(body) && return (embedding = nothing, layers = nothing, mlm = mlm)
        # This is the word table's contribution from predicting letters. We add it to
        # the contribution from looking up letters after reaching the start of the encoder.
        decoder = product(m.backend, head.h, dy, false, true)
    end
    isnothing(last_hidden) || (dx .+= reshape(last_hidden, size(dx)))
    layers = Vector{eltype(ps.layers)}(undef, length(ps.layers))
    extra = layer_seed(hidden, length(layers))
    isnothing(extra) || (dx .+= reshape(extra, size(dx)))
    # Each block receives the gradient from the next one.
    # A custom loss can also depend directly on an earlier hidden vector
    # or attention matrix, so add that contribution at its own layer.
    for i in reverse(eachindex(layers))
        storage = isnothing(workspace) ? nothing : workspace.layers[i]
        dx, layers[i] = block_gradient(
            m, ps.layers[i], body.layers[i], dx, storage, layer_seed(attentions, i),
            layer_seed(hidden, i-1))
    end
    e = ps.embedding
    dx, dnorm = norm_gradient!(dx, e.norm, body.norm)
    # PAD has no lookup gradient. The tied decoder still contributes to it.
    word = embedding_gradient(e.word, dx, input.ids; padding = true)
    isnothing(decoder) || (word .+= decoder)
    position = isnothing(workspace) ? embedding_gradient(e.position, dx, input.positions) :
               embedding_gradient!(workspace.position, dx, input.positions)
    segment = embedding_gradient(e.segment, dx, input.segments)
    return (; embedding = (; word, position, segment, norm = dnorm),
        layers = ntuple(i -> layers[i], Val(length(ps.layers))), mlm)
end

function mlm_backward(m, ps, data, tape, seed = 1.0f0, workspace = nothing)
    dy = isone(seed) ? tape.delta : tape.delta .* Float32(seed)
    return bert_gradient(m, ps, data.input, tape, dy, workspace)
end

# A reverse rule (rrule) tells automatic differentiation how to handle a Lux call.
# It returns the result and a function called the pullback. Given how each
# output affects the loss, this function works out how each argument affects it.
# Lux layer rule for custom objectives. Labels and integer token indices are
# data. The layer itself has no differentiable state or trainable fields.
function CRC.rrule(m::BertEncoder, input, ps, st)
    y, tape = bert_forward(m, input, ps, Val(true))
    function pullback(delta)
        seed = CRC.unthunk(delta)
        out = seed isa CRC.AbstractZero ? nothing : optional_seed(seed[1])
        isnothing(out) && return (CRC.NoTangent(), CRC.NoTangent(),
            CRC.ZeroTangent(), CRC.NoTangent())
        logits = optional_seed(out.logits)
        dy = if !isnothing(logits)
            reshape(convert(typeof(y.logits), logits), :, length(input.ids))
        end
        grad = bert_gradient(m, ps, input, tape, dy, nothing,
            optional_seed(out.last_hidden_state), optional_seed(out.hidden_states),
            optional_seed(out.attentions))
        # The four entries correspond to m, input, ps and st.
        # Only ps has weights to adjust. ProjectTo gives their gradients
        # the same structure as ps. NoTangent marks the other arguments.
        return CRC.NoTangent(), CRC.NoTangent(), CRC.ProjectTo(ps)(grad), CRC.NoTangent()
    end
    return (y, st), pullback
end

"""
    loss_and_gradient(model, parameters, state, batch::MLMBatch; scope=:all)

Compute masked cross-entropy and explicit Lux parameter gradients without
mutating weights. Return `(; loss, gradients)`. With `scope=:head` the encoder,
including its tied word table, is frozen. Its gradients are `nothing` and
Optimisers.jl skips those subtrees. Execute updates with Lux.Training.
"""
Base.@constprop :aggressive function loss_and_gradient(
        m::BertEncoder, ps, st, data::MLMBatch; scope = :all)
    scope in (:all, :head) || throw(ArgumentError("scope must be :all or :head"))
    return _loss_and_gradient(m, ps, data, Val(scope))
end

"""
    loss_and_gradient!(workspace::GradientWorkspace, model, parameters, state, batch)

Compute the full CPU gradient as in [`loss_and_gradient`](@ref). Uses the
workspace's storage for the large gradients. Apply them before reusing the
workspace. Neither the parameters nor the state are mutated.
"""
function loss_and_gradient!(workspace::GradientWorkspace, m::BertEncoder, ps, st, data::MLMBatch)
    ps.embedding.position isa Matrix{Float32} ||
        throw(ArgumentError("GradientWorkspace requires CPU Float32 parameters"))
    size(ps.embedding.position) == size(workspace.position) &&
    length(ps.layers) == length(workspace.layers) ||
        throw(DimensionMismatch("workspace does not match encoder dimensions"))
    return _loss_and_gradient(m, ps, data, Val(:all), workspace)
end

function _loss_and_gradient(m, ps, data, scope, workspace = nothing)
    tape = mlm_forward(m, ps, data, scope)
    return (; loss = tape.loss, gradients = mlm_backward(m, ps, data, tape, 1.0f0, workspace))
end

"""
    training_loss(model, parameters, state, batch::MLMBatch)

Return the mean cross-entropy over labeled tokens in the batch.
ChainRules supplies first-order derivatives with respect to the parameters.
"""
function training_loss(m::BertEncoder, ps, st, data::MLMBatch)
    y, _ = m(data.input, ps, st)
    return first(mlm_objective(reshape(y.logits, size(y.logits, 1), :), data.labels, data.count))
end

"""
    training_objective(model, parameters, state, batch)

Full-network objective for `Lux.Training.single_train_step!`. Return the
scalar [`training_loss`](@ref), unchanged layer state and empty statistics.
Use [`loss_and_gradient`](@ref) for head-only updates.
"""
training_objective(m::BertEncoder, ps, st, batch::MLMBatch) = (
    training_loss(m, ps, st, batch), st, (;))

# When the loss itself is differentiated, the pullback starts from a single number.
# It is 1 for the loss on its own and can change if the caller scales the loss.
function CRC.rrule(::typeof(training_loss), m::BertEncoder, ps, st, data::MLMBatch)
    tape = mlm_forward(m, ps, data, Val(:all))
    function pullback(cotangent)
        seed = CRC.unthunk(cotangent)
        seed isa CRC.AbstractZero && return (CRC.NoTangent(), CRC.NoTangent(),
            CRC.ZeroTangent(), CRC.NoTangent(), CRC.NoTangent())
        grad = mlm_backward(m, ps, data, tape, seed)
        return CRC.NoTangent(), CRC.NoTangent(), CRC.ProjectTo(ps)(grad), CRC.NoTangent(),
        CRC.NoTangent()
    end
    return tape.loss, pullback
end

"""
    parameter_snapshot(reference, parameters)

Validate and copy a Float32 Lux parameter tree for inference. Both trees must
have the same types, paths, shapes and device. Return the independent copy
and a digest of sorted paths, shapes and little-endian tensor hashes. The
digest identifies parameter contents across devices, independently of any
upstream checkpoint file. Intended for completed updates, outside hot loops.
"""
function parameter_snapshot(reference, parameters)
    typeof(parameters) === typeof(reference) ||
        throw(ArgumentError("the Float32 parameter tree must match the source model"))
    MLDataDevices.get_device(parameters) == MLDataDevices.get_device(reference) ||
        throw(ArgumentError("parameters and model must be on the same device"))
    # The optimizer may continue changing its arrays. Copy them before assigning an
    # identity so later updates cannot invalidate predictions cached for this snapshot.
    snapshot = deepcopy(parameters)
    contents = IOBuffer()
    for path in sort!(_native_paths!(String[], snapshot, ""))
        a = _parameter_at(snapshot, path)
        size(a) == size(_parameter_at(reference, path)) ||
            throw(DimensionMismatch("invalid tensor size at $path"))
        host = a isa Array ? a : Array(a)
        all(isfinite, host) || throw(ArgumentError("nonfinite parameters at $path"))
        println(contents, path, '\t', join(size(a), 'x'), '\t', _tensor_digest(host))
    end
    return snapshot, bytes2hex(SHA.sha256(take!(contents)))
end

"""
    with_parameters(encoder, parameters)

Create a read-only inference snapshot after fine-tuning. The new encoder
accepts the same high-level API and has a fresh cache identity. Its
`files.identity.source` identifies the original checkpoint.
"""
function with_parameters(enc::Pretrained, parameters)
    ps, digest = parameter_snapshot(enc.parameters, parameters)
    identity = (; checkpoint = :fine_tuned, parameters_sha256 = digest, source = enc.files.identity)
    return Pretrained(
        enc.model, ps, enc.state, merge(enc.files, (; identity)), enc.device, enc.precision)
end
