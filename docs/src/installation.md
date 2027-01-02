# Installation and weights

## From the General registry

Start Julia 1.10 or later in your project environment and run

```julia
using Pkg
Pkg.add("ProtBERT")
```

## From a local checkout

For local development, run these commands in the directory containing
the package's `Project.toml`.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=.
```

This starts a Julia session with ProtBERT available. To work in a separate
application instead, start Julia in that application's environment and
develop a local checkout. For example, from a parent directory containing
`ProtBERT.jl/`, run `julia --project=my-analysis` and enter

```julia
using Pkg
Pkg.develop(path = "ProtBERT.jl")
```

Add optional packages to this application. Pkg
[extensions](https://pkgdocs.julialang.org/v1/creating-packages/#Weak-dependencies)
activate when both packages are loaded. Installing or importing ProtBERT
leaves the model cache untouched.

## Optional CPU acceleration

Without an optional backend, inference uses Julia's active BLAS for matrix
products. To reproduce the tested setup on Linux x86-64 with AVX-512 SKX
support, press `]` in Julia and run this command in the application.

```text
pkg> add MKL_jll@2022.2.0
```

Pkg installs the OpenMP dependency automatically. Our test resolved
`IntelOpenMP_jll` 2023.2.0. Keep your application's `Manifest.toml` for
reproducible runs. To hold MKL at the tested version during upgrades,
use `pkg> pin MKL_jll`.

Installing the package alone leaves the extension inactive. In the same
project, load the library before creating the encoder.

```julia
using MKL_jll, ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert_bfd)
ProtBERT.cpu_math(enc)  # :torch_mkl on the tested system
```

The [CPU settings](numerics.md#CPU-settings) explain how the loader
selects and checks this backend, how to require it, and how to keep
Julia's active BLAS.

## Pick a checkpoint

A *checkpoint* is a saved set of trained parameters. Each checkpoint
occupies 1,684,058,277 bytes on disk, plus four small metadata files.
Both accept the same input format. The outputs depend on the weights.

| Julia name | Source |
|:--|:--|
| `:prot_bert_bfd` (default) | [Rostlab/prot_bert_bfd](https://huggingface.co/Rostlab/prot_bert_bfd/tree/6c5c8a55a52ff08a664dfd584aa1773f125a0487) |
| `:prot_bert` | [Rostlab/prot_bert](https://huggingface.co/Rostlab/prot_bert/tree/7a894481acdc12202f0a415dd567f6cfdb698908) |

Check the exact revision and SHA-256 digests without downloading anything.

```jldoctest
julia> using ProtBERT

julia> id = ProtBERT.checkpoint_identity(:prot_bert_bfd);

julia> id.repository, id.revision
("Rostlab/prot_bert_bfd", "6c5c8a55a52ff08a664dfd584aa1773f125a0487")
```

To download just the vocabulary and model settings, pass `weights = false`.

```julia
using ProtBERT
metadata = ProtBERT.checkpoint_files(:prot_bert_bfd; weights = false)
metadata.config.hidden_size  # 1024
metadata.vocab              # tokens ordered by ID
```

Load the model once and reuse it.

```julia
enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = :cpu)
```

The loader fetches any missing files for the selected revision with
[HuggingFaceApi.jl](https://github.com/FluxML/HuggingFaceApi.jl).
It checks the SHA-256 of every requested file against the package's
`data/checkpoints.toml`. A mismatch raises an error. When reading the original
binary, the loader checks and decodes the same open stream.

## Use a GPU

We [validated both models](validation.md#Hardware-coverage) on an Intel
Xeon Silver 4316 CPU and NVIDIA A40 GPUs. CUDA is the only GPU backend
we have tested on physical hardware.

Load the Julia package for your GPU before calling `load_pretrained`.
The `device` keyword controls what happens if no GPU is available.

- `:cpu` (the default) always uses the CPU.
- `:gpu` requires a working GPU backend and raises an error if none is available.
- `:auto` selects a GPU when available and otherwise uses the CPU. It does
  not retry a failed GPU operation on the CPU.

### NVIDIA GPUs

Add CUDA.jl to your application with `Pkg.add("CUDA")`.

```julia
using CUDA, ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert; device = :gpu)
hidden = ProtBERT.embeddings(enc, "MPEPTIDE")
```

To select a particular NVIDIA GPU, install Lux, CUDA and cuDNN in the
application and pass a Lux device.

```julia
using Lux, CUDA, cuDNN, ProtBERT
dev = Lux.gpu_device(1; force = true)
enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = dev)
```

Lux device numbers start at 1. On a multi-GPU CUDA host, the high-level
inference functions restore the caller's previous active device.
CUDA.jl chooses a toolkit compatible with your GPU and driver. For offline
GPU use, load CUDA.jl and check `CUDA.functional()` while online first.
The [bitwise reference test](numerics.md#NVIDIA-GPU-settings) selects
CUDA 12.1 in its own project.

### Other GPU backends

[Lux](https://lux.csail.mit.edu/stable/manual/gpu_management) can also
select Apple GPUs through Metal.jl, AMD GPUs through AMDGPU.jl, Intel
GPUs through oneAPI.jl and compatible devices through OpenCL.jl.
**These options are experimental and untested with ProtBERT.jl.**
Lux may detect a device even if it cannot run every operation in the model.

To try [Metal.jl](https://metal.juliagpu.org/stable/) on a Mac with Apple
silicon, run `Pkg.add("Metal")` in your application. Start a fresh Julia
session with Metal as the only GPU backend. Use the same `device = :gpu`
setting as for CUDA.

```julia
using Metal, ProtBERT

enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = :gpu)
println(ProtBERT.numerical_profile(enc).device)
hidden = ProtBERT.embeddings(enc, "MPEPTIDE")
```

Check that the reported device is a `MetalDevice`. Keep the default
settings on non-CUDA GPUs. The options `gpu_math = :pytorch` and
`projection_layout = :row_major` require CUDA. The accuracy and timing
measurements on NVIDIA GPUs apply only to the configurations we tested.

## Prefetch for offline use

To place a complete checkpoint in a particular Hub cache, run the first
call while connected. The second call requires an existing snapshot.

```julia
using ProtBERT
files = ProtBERT.checkpoint_files(:prot_bert_bfd; cache_dir = "hub")
println(files.directory)

enc = ProtBERT.load_pretrained(
    :prot_bert_bfd; cache_dir = "hub", local_files_only = true
)
```

Without `cache_dir`, ProtBERT uses `PROTBERT_CACHE`, then the standard Hub
settings (`HF_HUB_CACHE` or the `hub` directory under `HF_HOME`).
Setting `HF_HUB_OFFLINE=1` also forces offline Hub access.
A snapshot may contain symbolic links to files elsewhere in the cache.
Keep the whole cache when moving it, or copy the actual files as described
below.

If you already have an unpacked directory with `config.json`, `vocab.txt`,
`tokenizer_config.json`, `special_tokens_map.json` and `pytorch_model.bin`,
use `model_dir` to skip the Hub. Choose one of `model_dir` and `cache_dir`.

```julia
enc = ProtBERT.load_pretrained(:prot_bert_bfd; model_dir = "original-bfd")
```

## Save a portable copy

A local JLD2 bundle can replace the original binary for offline inference.
This example writes to a new directory and uses the verified **CPU**
parameters. Allow space for both copies while converting.

```julia
using ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = :cpu)
bundle = mkdir("bfd-bundle")
for name in ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
    cp(joinpath(enc.files.directory, name), joinpath(bundle, name); follow_symlinks = true)
end
native_file = joinpath(bundle, "weights.jld2")
ProtBERT.save_parameters(native_file, enc.files, enc.parameters)

offline = ProtBERT.load_pretrained(
    :prot_bert_bfd; model_dir = bundle, native_file, local_files_only = true
)
```

The reader checks the model identity and compares each retained array with
its entry in `data/prot_bert_bfd.tsv` or `data/prot_bert.tsv`.
To produce your own inventory of the original checkpoint, use
`ProtBERT.load_pretrained(:prot_bert_bfd; inventory = "conversion.tsv")`.
Conversion preserves the original parameters and [model license](references.md).
For your own updated weights, see [Training and fine-tuning](training.md).
