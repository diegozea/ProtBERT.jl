# Data used by ProtBERT

These small text files let ProtBERT check what it loads and, on supported
CPUs, compare its predictions with PyTorch. The model weights stay in the
Hugging Face cache or a directory you choose.

| File | When ProtBERT uses it |
|---|---|
| [checkpoints.toml](checkpoints.toml) | To find the exact Hugging Face revision and verify the downloaded files for each model. |
| [cpu_reference.toml](cpu_reference.toml) | To check the optional MKL backend against saved PyTorch results when loading a model. |
| [prot_bert_bfd.tsv](prot_bert_bfd.tsv) | To check each array when saving or loading a native ProtBert-BFD archive. |
| [prot_bert.tsv](prot_bert.tsv) | To do the same for the separate ProtBERT checkpoint. |

## Which files will the loader use?

You can inspect either checkpoint offline, before downloading anything.

```julia
using ProtBERT
id = ProtBERT.checkpoint_identity(:prot_bert_bfd)  # or :prot_bert
id.repository, id.revision, id.weights_sha256
```

Each entry records the repository, revision, weight file size in bytes and
SHA-256 checksums for the weights, configuration, vocabulary, tokenizer
settings and special tokens. The loader checks the checksum of each requested
file. The size helps estimate the download. Use
`ProtBERT.checkpoint_files(:prot_bert_bfd; weights = false)` to fetch only
the four small files.

## What does the CPU check cover?

For each checkpoint, three test inputs have six checksums each. They cover
the embedding output, hidden states and attention at layers 1 and 30, and
the scores for every token before conversion to probabilities. The checksums
come from Transformers 4.44.2 with PyTorch 2.4.1 on CPU using four threads.
Automatic MKL selection requires an exact match on these examples. Other
inputs can still differ. See [CPU settings](../docs/src/numerics.md).

## How to read the conversion tables

Each row maps one of the 496 entries in a PyTorch checkpoint to its Julia
destination. The encoder and masked language model retain 490 distinct
arrays with 419,933,214 Float32 parameters. The decoder shares the input
embedding matrix and the output bias appears under two names. Both original
checkpoints also contain two pooler arrays and two next-sentence classifier
arrays that `BertForMaskedLM` leaves unused.

- `source` and `source_shape` describe the original PyTorch array.
- `identity` keeps the same axes. Embedding tables are transposed to
  `(hidden, index)` in Julia.
- `count` includes the full size of each entry. Exclude tied references and
  unused entries when counting parameters.
- The last column gives the SHA-256 of the destination array in Julia
  column-major order, using little-endian Float32 bytes. Unused tensors
  have no destination, so their last field is empty.

`ProtBERT.load_parameters(files; inventory = path)` writes a fresh table.
The development checks independently verify the converted arrays with
PyTorch. The JLD2 reader checks the model identity, archive schema, array
names, shapes, types and checksums.
