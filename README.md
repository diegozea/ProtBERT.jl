# ProtBERT.jl

<!-- badges: start -->
[![Active project](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![Stable documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://diegozea.github.io/ProtBERT.jl/stable/)
[![Development documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://diegozea.github.io/ProtBERT.jl/dev/)
[![CI](https://github.com/diegozea/ProtBERT.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/diegozea/ProtBERT.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Codecov](https://codecov.io/gh/diegozea/ProtBERT.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/diegozea/ProtBERT.jl)
[![Coveralls](https://coveralls.io/repos/github/diegozea/ProtBERT.jl/badge.svg?branch=main)](https://coveralls.io/github/diegozea/ProtBERT.jl?branch=main)
[![Tested with Aqua.jl](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
<!-- badges: end -->

This is a pure Julia implementation of ProtBERT. It predicts a 
masked amino acid from its surrounding sequence. It also returns 
**embeddings**, vectors that describe each residue in context, and 
**attention**, the weight each position gives to every other position.

The original [ProtBert-BFD](https://huggingface.co/Rostlab/prot_bert_bfd/tree/6c5c8a55a52ff08a664dfd584aa1773f125a0487)
and [ProtBERT](https://huggingface.co/Rostlab/prot_bert/tree/7a894481acdc12202f0a415dd567f6cfdb698908)
models run as native Lux layers on CPU and GPU without Python.
You can train or fine-tune the full model or just the prediction head.

> **AI development disclosure**
>
> We used GPT-6.3-Astra to generate almost all of the Julia code in ProtBERT.jl.
> The development conversation included more than 80 prompts before the
> first commit. We reviewed the code, tuned performance, wrote documentation
> and tested for bitwise agreement with the original Python implementation.

## Start on the CPU

In Julia 1.10 or later, install ProtBERT from the General registry.

```julia
using Pkg
Pkg.add("ProtBERT")
```

For local development, run these commands from the package directory instead.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=.
```

`ProtBERT.load_pretrained()` loads **ProtBert-BFD** by default. You can select it
explicitly with `:prot_bert_bfd`. Pass `:prot_bert` to load **ProtBERT** instead.

The first time you load a model, `load_pretrained` automatically downloads
any files missing from the Hugging Face Hub cache. The weights take about
**1.68 GB** per model. Later calls reuse the cached files, even after you
restart Julia. The loader verifies the weights and metadata on every load.

To [work offline](docs/src/installation.md#prefetch-for-offline-use), load
the model once while connected and keep the cache intact. If you set
`cache_dir`, use the same directory each time. Pass `local_files_only = true`
to prevent downloads. If a required file is missing, `load_pretrained`
raises an error.

```julia
using ProtBERT

const MODEL = ProtBERT.load_pretrained(:prot_bert_bfd; device = :cpu)

predictions = ProtBERT.predict_masked(MODEL, "MAG"; masked_positions = [2])
predictions[1].token  # "A", the top prediction for the second residue
maximum(predictions[1].probabilities)  # probability of that prediction

features = ProtBERT.embeddings(MODEL, "MKTAY"; residues_only = true)
size(features[1])  # (1024, 5)

attention = ProtBERT.attentions(MODEL, "MKTAY"; residues_only = true)
size(attention[1])  # (16, 5, 5), ordered by head, query and key
```

Positions start at 1, so the model sees `M [MASK] G`. `predictions[1]`
is the result for the first masked residue. With `residues_only = true`,
`features[1]` and `attention[1]` contain the first sequence's results
without special tokens or padding.

Reuse `MODEL` for subsequent calls. To use an NVIDIA GPU, add CUDA.jl
to your application, run `using CUDA` and pass `device = :gpu`.
CUDA is the only GPU backend we have tested with ProtBERT.jl.

## Inference speed and accuracy

We compared final-layer residue attention with the original Hugging Face
model in PyTorch. We timed both checkpoints after warm-up, with output
caching disabled, over two runs on four sequences of 36–76 residues.

- **CPU** — On an Intel Xeon Silver 4316, Julia with four MKL threads ran
  about as fast as Python. Julia's default OpenBLAS backend was slower
  than Python on this CPU.
- **GPU** — On an NVIDIA A40, Julia achieved a **mean speedup of 2.10×**
  over Python with CUDA 12.1 and `gpu_math = :pytorch`.

The MKL and CUDA 12.1 runs matched PyTorch's Float32 outputs bit for bit
on their respective devices. Julia and PyTorch produced identical top predictions at
every tested mask. With Julia's default settings on CUDA 13.5, the maximum absolute
difference occurred in the logits. On the A40 used for testing, this difference was
only `7.53e-5`, comparable to the numerical variation between PyTorch's own
CPU and GPU runs (`7.12e-5`).

<!-- end-of-docs -->

[Compare speed and accuracy with PyTorch](docs/src/validation.md) for both checkpoints.

## Documentation

The [ProtBERT.jl manual](docs/src/) shows how to choose a model and run
predictions on a CPU or GPU. The [GPU guide](docs/src/installation.md#use-a-gpu)
covers NVIDIA CUDA and untested alternatives, including Apple Metal.

- [Predict masked residues in a batch of sequences](docs/src/inference.md#predict-one-or-more-masked-residues)
- [See how much attention one residue gives another](docs/src/inference.md#read-attention-in-the-right-direction)
- [Train ProtBERT with Lux](docs/src/training.md)
- [Fine-tune the full ProtBERT model](docs/src/training.md#fine-tune-a-pretrained-model)
  or [update only its prediction head](docs/src/training.md#update-only-the-prediction-head)

The [developer guide](CONTRIBUTING.md) explains how to run the tests and
[build the manual locally](CONTRIBUTING.md#build-the-manual).

## Citation and licenses

[Software citation](CITATION.cff) · [References](docs/src/refs.bib)

Please cite Elnaggar et al., [*ProtTrans*](https://doi.org/10.1109/TPAMI.2021.3095381)
(IEEE TPAMI, 2022).

Diego Javier Zea and contributors license the Julia implementation under
[MIT](LICENSE).

See the [third-party notices](THIRD_PARTY_NOTICES.md) for the licenses
and attribution of pretrained models, dependencies and adapted code.
