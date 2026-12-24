# Training and fine-tuning

Use the same Lux layer for prediction and training.
The trainable arrays live in `ps`, the parameters.
The layer state `st` is empty because both encoders have zero dropout
and use no running statistics. A training pass keeps the intermediate
values needed for the gradient.

## Make a training batch

Choose which residues to hide. The unmasked token at each chosen
position becomes the target. For example, position 2 in `MAG` is A,
whose token ID is 6. The label appears at token 3 because of `[CLS]`.

```jldoctest
julia> using ProtBERT

julia> batch = ProtBERT.training_batch("MAG"; masked_positions = [2]);

julia> batch.count
1

julia> Tuple(batch.labels)
(-100, -100, 6, -100, -100)
```

The loss is the mean negative log probability of the labeled tokens
across the whole batch. A label of `-100` tells the loss to ignore that
position. Each batch needs at least one target.

To choose a different masking strategy, prepare a `TokenBatch` with
the input tokens you want the model to see. Then call
`ProtBERT.training_batch(tokens, labels; device = :cpu)`. Pass a
token × batch matrix of **zero-based** target IDs. Set the labels
at special tokens and padding to `-100`.

## Try a small layer without downloading weights

A fresh layer helps test the shape of the data and the training loop.
The example uses a small model with two layers, 16 features and two
attention heads. Add `LuxCore` to an application to run it there.

```jldoctest
julia> using ProtBERT, LuxCore, Random

julia> model = ProtBERT.BertEncoder(;
           hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2
       );

julia> ps, st = LuxCore.setup(Xoshiro(31), model);

julia> batch = ProtBERT.training_batch("MAG"; masked_positions = [2]);

julia> loss, grad = ProtBERT.loss_and_gradient(model, ps, st, batch);

julia> isfinite(loss), size(grad.embedding.word), length(grad.layers)
(true, (16, 30), 2)
```

The full-size `ProtBERT.BertEncoder()` creates a layer with
419,933,214 parameters. Initializing it requires about 1.56 GiB of
Float32 storage before gradients, activations and optimizer state.
Use `load_pretrained` for the trained Rostlab parameters.

## Fine-tune a pretrained model

Add the training packages in the [application environment](installation.md).

```julia
using Pkg
Pkg.add(["Lux", "Optimisers", "Zygote"])
```

This example takes a single gradient step. It trains a copy so that the
original model and its cached results remain usable. It can require
several GiB of memory. For NVIDIA hardware, load CUDA first and choose
`device = :gpu` for both the encoder and the batch.

The function below takes the encoder and the masked batch. `TrainState`
holds the model, its parameters, the layer state and the optimizer.
Zygote calculates how the loss changes with each parameter. Plain
gradient descent then takes a small step in the opposite direction.

```jldoctest finetune; output = false
using ProtBERT, Lux, Optimisers, Zygote

function finetune_mlm(enc, batch)
    ts = Lux.Training.TrainState(
        enc.model, deepcopy(enc.parameters), Lux.trainmode(enc.state),
        Optimisers.Descent(2f0^-10)
    )
    _, loss, _, ts = Lux.Training.single_train_step!(
        Lux.AutoZygote(), ProtBERT.training_objective, batch, ts
    )
    return ts, loss
end

# output

finetune_mlm (generic function with 1 method)
```

Hide one residue in the first sequence and two in the second.
`training_batch` keeps the original letters as the correct answers.

```jldoctest finetune
julia> batch = ProtBERT.training_batch(
           ["MAUQW", "DLBZOGYFTP"]; masked_positions = [[2], [7, 9]]
       );

julia> batch.count
3
```

Before loading the full checkpoint, you can test the same function on
a small layer. The loss should be finite, the update should change
the copy and the original parameters should stay intact.

```jldoctest finetune
julia> using Random

julia> model = ProtBERT.BertEncoder(hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2);

julia> ps, st = Lux.setup(Xoshiro(31), model);

julia> original = copy(ps.mlm.bias);

julia> small = (; model, parameters = ps, state = st);

julia> ts, loss = finetune_mlm(small, batch);

julia> ts.step, isfinite(loss), ts.parameters.mlm.bias != original, ps.mlm.bias == original
(1, true, true, true)
```

For the actual fine-tuning step, pass the pretrained encoder instead.
A single update demonstrates the mechanics. You need separate validation
data to assess whether accuracy has improved.

```julia
enc = ProtBERT.load_pretrained(:prot_bert_bfd)
ts, loss = finetune_mlm(enc, batch)
```

Use the returned `ts` on the next step. This also applies to mutating
calls. Keep the parameters, optimizer state and batches on the same
device. An existing batch moves with `Lux.gpu_device()(batch)` or
`Lux.cpu_device()(batch)`. See [Lux.Training](https://lux.csail.mit.edu/stable/api/Lux/utilities)
for the training state and update interface.

## Update only the prediction head

To train the part of the network that predicts a token from a hidden
state, replace the `single_train_step!` call above with

```julia
loss, grad = ProtBERT.loss_and_gradient(
    ts.model, ts.parameters, ts.states, batch; scope = :head
)
ts = Lux.Training.apply_gradients!(ts, grad)
```

This updates five arrays in `ps.mlm`, including the decoder bias.
The encoder and the word table stay fixed. The same word table serves
both the embedding lookup and the output decoder, so updating that
table would also change the encoder. Frozen subtrees receive `nothing`
gradients. With the default `scope = :all`, the word table receives both
the lookup and decoder contributions.

To freeze just the first encoder block during a full update, use
[Optimisers.freeze! and thaw!](https://fluxml.ai/Optimisers.jl/stable/api/).

```julia
Optimisers.freeze!(ts.optimizer_state.layers[1])
_, loss, _, ts = Lux.Training.single_train_step!(
    Lux.AutoZygote(), ProtBERT.training_objective, batch, ts
)
Optimisers.thaw!(ts.optimizer_state.layers[1])
```

This keeps the first block's parameters and optimizer history fixed
while computing the full gradient. Head-only mode also skips the
backward pass through the encoder.

## Use the updated model

```julia
updated = ProtBERT.with_parameters(enc, ts.parameters)
tokens = ProtBERT.tokenize("MAUQW"; masked_positions = [2])
size(ProtBERT.masked_logits(updated, tokens))  # (30, 7, 1)
pred = only(ProtBERT.predict_masked(updated, tokens))
```

The loss returned by `finetune_mlm` was measured before the update.
The logits and prediction above use the updated parameters.

`with_parameters` validates the shapes, device and finiteness of the
updated arrays, copies them and assigns a new content digest. Use it
when switching to inference. Treat each snapshot as read-only.
`updated.files.identity.checkpoint` is `:fine_tuned`. Its `source`
field identifies the original model.

For resuming training, save the parameters, optimizer rule and state,
step count and model configuration to a separate trusted checkpoint.
Record the data order and random generator state for reproducibility.
`ProtBERT.save_parameters` is reserved for verified original parameters.

## Custom objectives and gradient storage

For a custom loss, prepare a device input outside the differentiated
function and call the layer directly. This small example demonstrates
how to pass a gradient through a selected attention layer.

```julia
tokens = ProtBERT.tokenize("MACL")
x = ProtBERT.inference_input(tokens; attention_layers = (1,), device = enc.device)

function attention_objective(model, ps, st, x)
    y, st = model(x, ps, st)
    return sum(abs2, y.attentions[1]), st, (;)
end
```

The layer supports first-order parameter gradients for
`last_hidden_state`, selected `hidden_states` and `attentions`, and
optional `logits`. Tokens are fixed inputs. Keep file access,
tokenization and output caching outside the objective. Run a fresh
gradient calculation for each step. With Zygote 0.7.22, repeatedly
calling the same pullback for an objective that indexes a dictionary
can accumulate gradients.

## Reuse gradients for CPU training

For repeated full CPU updates, allocate a
`ProtBERT.GradientWorkspace(ts.parameters)` once per loop. Pass it as
the first argument of `ProtBERT.loss_and_gradient!` and consume the
result before the next call overwrites the storage.

The following optional example uses plain gradient descent and the
standard ProtBERT parameter layout. Each task updates a separate group
of weights. For short sequences it also skips unused columns of the
40,000-position table. Use the ordinary Lux update for momentum, weight
decay or custom parameter sharing. Those options can change which
parameters need an update.

Add `Setfield` to your training environment to run this example. Start
Julia with `--threads=4` to let the updates run in parallel.

```jldoctest cpu_sgd; output = false
module CPUTraining

# Each encoder block has separate parameters. The decoder shares the
# word embeddings, so we update that matrix only once.
using Lux, Optimisers, ProtBERT
using Setfield: @set

function update_group!(state, ps, gradients)
    new_state, updated = Optimisers.update!(state, ps, gradients)
    new_state === state && updated === ps ||
        error("Use Lux.Training.apply_gradients! for a non-mutating optimizer")
    return nothing
end

# Plain SGD has no momentum or weight decay. Positions beyond the last
# lookup have zero gradient, even for padded batches or repeated positions.
# Avoid copying a large prefix when custom indices reach far into the table.
function update_embedding!(state, p, g, n)
    2n >= size(p.position, 2) && return update_group!(state, p, g)
    # @set builds a named tuple with a shorter position table. Only those
    # columns need an update. Copy them back into the full table afterwards.
    active = @set p.position = p.position[:, 1:n]
    gradient = @set g.position = view(g.position, :, 1:n)
    update_group!(state, active, gradient)
    copyto!(view(p.position, :, 1:n), active.position)
    return nothing
end

function apply_sgd!(ts, grad, n)
    ps, os = ts.parameters, ts.optimizer_state
    # The tasks can run in parallel because each owns a different set of weights.
    # The shared word table is updated just once by the embedding task.
    # @sync waits for every task to finish before the next prediction can use the weights.
    @sync begin
        Threads.@spawn update_embedding!(os.embedding, ps.embedding, grad.embedding, n)
        Threads.@spawn update_group!(os.mlm, ps.mlm, grad.mlm)
        for i in eachindex(ps.layers)
            Threads.@spawn update_group!(os.layers[i], ps.layers[i], grad.layers[i])
        end
    end
    return nothing
end

"""
    step!(workspace, ts, data) -> updated_state, loss

Take one CPU step with plain gradient descent. Pass the returned state
to the next call so that the update count stays current.
"""
function step!(workspace::ProtBERT.GradientWorkspace, ts, data)
    ts.optimizer isa Optimisers.Descent || throw(ArgumentError("this example uses plain SGD"))
    # The workspace holds the large arrays for the gradients.
    # Apply this update before the next step reuses those same arrays.
    loss, grad = ProtBERT.loss_and_gradient!(workspace, ts.model, ts.parameters, ts.states, data)
    apply_sgd!(ts, grad, maximum(data.input.positions))
    return (@set ts.step += 1), loss
end

end

# output

CPUTraining
```

Compare one step with the ordinary Lux update on a small, reproducible
model. Both paths should return the same loss and parameter values.

```jldoctest cpu_sgd
julia> using Lux, Optimisers, ProtBERT, Random

julia> model = ProtBERT.BertEncoder(hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2);

julia> ps, st = Lux.setup(Xoshiro(31), model);

julia> batch = ProtBERT.training_batch("MAG"; masked_positions = [2]);

julia> ts = Lux.Training.TrainState(model, ps, st, Optimisers.Descent(2f0^-10));

julia> reference = deepcopy(ts);

julia> loss, grad = ProtBERT.loss_and_gradient(model, reference.parameters, st, batch);

julia> reference = Lux.Training.apply_gradients!(reference, grad);

julia> workspace = ProtBERT.GradientWorkspace(ts.parameters);

julia> ts, result = CPUTraining.step!(workspace, ts, batch);

julia> ts.step, result == loss, ts.parameters == reference.parameters
(1, true, true)
```

For another step, call `CPUTraining.step!(workspace, ts, batch)` with
the returned `ts` and your next batch.
