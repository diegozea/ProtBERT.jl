# Inference

## Prepare a sequence or batch

`ProtBERT.tokenize` accepts a single string or a vector of sequences.
It uppercases ASCII letters, removes whitespace and maps U, Z, O and B
to X. Gaps, punctuation, and unsupported letters such as J raise an
error. Supply just the sequence, without a FASTA header.

To hide a residue, pass its **one-based position** in the sequence after
whitespace removal. In a batch, give one list of positions per sequence.
This example masks the A in the first sequence and leaves C visible in
the second.

```jldoctest
julia> using ProtBERT

julia> b = ProtBERT.tokenize(["ma u", "C"]; masked_positions = [[2], Int[]]);

julia> Tuple(b.lengths)
(5, 3)

julia> Tuple(b.input_ids[:, 1])
(2, 21, 4, 25, 3)

julia> Tuple(b.input_ids[:, 2])
(2, 23, 3, 0, 0)

julia> Tuple(b.residue_map[:, 1])
(0, 1, 2, 3, 0)

julia> Tuple(b.attention_mask[:, 2])
(true, true, true, false, false)
```

Read each column from top to bottom. The first column means
`[CLS] M [MASK] X [SEP]`. The second means `[CLS] C [SEP] [PAD] [PAD]`.
The tokenizer adds start and end tokens even to an empty sequence.
Only shorter members of a batch need padding. A single sequence of
length `L` occupies `L + 2` token positions.

Each matrix in a `TokenBatch` has axes **token × batch**.

| Field | Meaning |
|:--|:--|
| `input_ids` | Zero-based vocabulary IDs, including special tokens |
| `position_ids` | Absolute positions starting at zero |
| `token_type_ids` | All zeros for ordinary single sequences |
| `attention_mask` | True for keys visible to attention |
| `residue_map` | One-based residue position, or zero for a special token or padding |

`lengths` is a vector counting the valid tokens in each column, including
`[CLS]` and `[SEP]`. A masked residue retains its position. Use `masked_positions` to
insert masks. The tokenizer rejects a literal `[MASK]` inside a sequence.

## Extract residue embeddings

An embedding summarizes a residue in the context of its sequence.
Both checkpoints use 1,024 features per token. To get one embedding
matrix per unpadded protein, use `residues_only = true`.

```julia
using ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert_bfd)
seqs = ["MKTAY", "HCW"]
features = ProtBERT.embeddings(enc, seqs; residues_only = true)
size(features[1])  # (1024, 5)
size(features[2])  # (1024, 3)
```

## Inspect a masked batch

Hide the T in `MKTAY` and leave `HCW` intact. The longer sequence needs
seven tokens, including the two boundary tokens. The shorter one gets
two padding tokens.

```jldoctest inspect_batch
julia> using ProtBERT

julia> seqs, masks = ["MKTAY", "HCW"], [[3], Int[]];

julia> batch = ProtBERT.tokenize(seqs; masked_positions = masks);

julia> Tuple(batch.lengths), size(batch.input_ids)
((7, 5), (7, 2))

julia> batch.input_ids[4, 1], Tuple(batch.attention_mask[:, 2])
(4, (true, true, true, true, true, false, false))
```

Use `encode` to keep selected layers. Layer 0 contains the starting
vectors after normalization, layer 15 is halfway through the model
and layer 30 is the last. The final vectors are always returned.
For the attention calculation below we use the original, unmasked letters.

```jldoctest inspect_batch; output = false
using ProtBERT

function inspect_batch(enc, seqs, masks)
    batch = ProtBERT.tokenize(seqs; masked_positions = masks)
    out = ProtBERT.encode(enc, batch; hidden_layers = (0, 15), attention_layers = (30,))
    predictions = ProtBERT.predict_masked(enc, batch)
    attention = ProtBERT.attentions(enc, seqs; residues_only = true)
    return out, predictions, attention
end

# output

inspect_batch (generic function with 1 method)
```

Try it with the encoder you loaded earlier. The shapes below depend
on sequence lengths and the number of attention heads. The offline
doctest uses a narrow, untrained layer to check these same shapes.

```@meta
DocTestSetup = quote
    using LuxCore, Random
    model = ProtBERT.BertEncoder(hidden_size = 32, num_hidden_layers = 30, num_attention_heads = 16)
    ps, st = LuxCore.setup(Xoshiro(97), model)
    files = (; identity = (; checkpoint = :initialized), vocab = ProtBERT.VOCAB)
    enc = ProtBERT.Pretrained(model, ps, st, files, :cpu, :float32)
end
```

```jldoctest inspect_batch
julia> out, predictions, attention = inspect_batch(enc, seqs, masks);

julia> size(out.attentions[30])
(16, 7, 7, 2)

julia> size(attention[1]), size(attention[2])
((16, 5, 5), (16, 3, 3))

julia> p = only(predictions);

julia> p.batch, p.residue, sum(p.probabilities) ≈ 1
(1, 3, true)
```

```@meta
DocTestSetup = nothing
```

With the original ProtBert-BFD weights, the top prediction is K.
A model can predict a different residue from the one we hid. The
pretrained tests check these results separately.

```julia
size(out.last_hidden_state)  # (1024, 7, 2)
size(out.hidden_states[15])  # (1024, 7, 2)
p.token                      # "K"
```

The full outputs keep special tokens and padding. Use the batch
metadata to match columns to residues. For example,
`out.last_hidden_state[:, 2, 1]` describes the first residue, M.

## Read attention in the right direction

An attention head assigns a distribution of weights to the visible
positions in the sequence. In `a[h, q, k]`, residue `q` is the query
and residue `k` is the key. The entry measures how much attention
`q` gives to `k` in head `h`. Reversing the two positions generally
gives a different number.

```julia
a = attention[1]
a[1, 2, 4]  # CPU example. K attends to A in the first head.
```

For one layer, `attentions` stops after computing the requested
probabilities. The default is layer 30. Attention first includes
`[CLS]` and `[SEP]` when computing probabilities. Cropping removes their
rows and columns afterward, leaving every retained value unchanged.
A residue-only row can therefore sum to less than one.

Padding hides **keys**. A padded query can still attend to the valid
keys and have a nonzero output. For full, padded batches, compare
valid positions using `lengths` or `residue_map`.

## Predict one or more masked residues

```julia
masked = ProtBERT.tokenize(["MKTAY", "HCW"]; masked_positions = [[3], [1]])
predictions = ProtBERT.predict_masked(enc, masked)
for p in predictions
    println((p.batch, p.residue, p.token, maximum(p.probabilities)))
end
```

The result contains one entry per mask, ordered by sequence then
residue. The top token and probabilities are returned on the CPU.
`p.probabilities[i]` corresponds to `enc.files.vocab[i]` and external
token ID `i - 1`. The probabilities include the entire vocabulary.
The model sees all requested masks at once.

For raw scores before softmax, use `ProtBERT.masked_logits(enc, masked)`.
Request `logits = true` in `encode` to compute scores and hidden states
together. The decoder shares its word table with the input embeddings.
An encoder-only call skips the decoder.

## Output axes

Here `T` counts tokens including special tokens and right padding,
`B` is the batch size and `L` is the length of one unpadded sequence.

| Output | Axes | Shape |
|:--|:--|:--|
| Full hidden states | feature × token × batch | `(1024, T, B)` |
| Full attention | head × query × key × batch | `(16, T, T, B)` |
| Logits | vocabulary × token × batch | `(30, T, B)` |
| Residue embeddings, per sequence | feature × residue | `(1024, L)` |
| Residue attention, per sequence | head × query residue × key residue | `(16, L, L)` |

Full arrays retain their batch axis even when `B = 1`. On CUDA, these
arrays and their residue-only slices stay on the GPU. Use `Array(a)`
to copy a result back to the CPU before scalar indexing.

## Use the Lux layer directly

The encoder exposes its layer, trainable parameters and state. Convert a
batch with `inference_input` once. It handles conversion of IDs to Julia
indices and moves the tensors to the selected device.

```julia
inputs = ProtBERT.inference_input(batch; device = enc.device, attention_layers = (30,))
outputs, new_state = enc.model(inputs, enc.parameters, enc.state)
```

Both checkpoints have zero dropout and an empty inference state.
See [Training and fine-tuning](training.md) for gradient calculations.
