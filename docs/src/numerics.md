# Performance and reproducibility

## Warmed inference compared with Python

Julia 1.12.7 and the original Hugging Face model (Transformers 4.44.2,
PyTorch 2.4.1) processed four sequences of 36, 46, 56 and 76 residues.
For each run, we summed the four per-sequence medians and divided the
Python total by the Julia total. The table shows the mean times and
the mean of the two speedup ratios. We rounded only after averaging.

| Output | Xeon, Python → Julia (ms) | Speedup | A40, Python → Julia (ms) | Speedup |
|:--|--:|--:|--:|--:|
| ProtBert-BFD residue attention | 471.42 → 438.37 | ≈1.08× | 74.01 → 34.78 | ≈2.13× |
| ProtBert-BFD hidden states | 469.00 → 447.03 | ≈1.05× | 72.23 → 35.73 | ≈2.02× |
| ProtBert-BFD logits | 471.58 → 449.01 | ≈1.05× | 73.41 → 35.79 | ≈2.05× |
| ProtBERT residue attention | 493.54 → 457.89 | ≈1.08× | 71.13 → 34.34 | ≈2.07× |
| ProtBERT hidden states | 472.20 → 449.11 | ≈1.05× | 70.40 → 35.57 | ≈1.98× |
| ProtBERT logits | 474.73 → 451.44 | ≈1.05× | 71.76 → 35.89 | ≈2.00× |

All timed outputs matched the corresponding PyTorch tensors bit for bit.
The CPU timings used four-thread MKL. In a separate OpenBLAS comparison
on the same Xeon, Julia took about 62% longer than Python for ProtBert-BFD
residue attention and 76% longer for ordinary ProtBERT attention.

## Reproduce the measurements

Use the same device for Julia and PyTorch. The
[validation report](validation.md#Warmed-comparisons-with-PyTorch) lists
the inputs and timings for each run.

- **CPU** — We used four cores of an Intel Xeon Silver 4316. On Linux
  x86-64 with AVX-512 SKX, [install MKL_jll 2022.2.0](installation.md#Optional-CPU-acceleration)
  and run `using MKL_jll` before loading the encoder. Pass `cpu_math = :auto`
  to require [verified four-thread MKL](numerics.md#CPU-settings).
- **NVIDIA GPU** — We used an A40 with TF32 disabled. For bitwise
  reproduction, use **CUDA 12.1** and `gpu_math = :pytorch`. CUDA.jl
  normally chooses a compatible toolkit. Only the
  [reference test](numerics.md#NVIDIA-GPU-settings) requests CUDA 12.1.

Load each model once and leave output caching disabled. After three
warm-up calls, alternate Julia and Python for 10 pairs of measurements
per input on CPU or 30 on GPU. Synchronize the GPU before stopping the
timer. Exclude loading and compilation. Repeat in fresh processes.

## Does a newer CUDA toolkit improve speed?

On one NVIDIA A40, the differences were small. With the default GELU
formula, newer toolkits used slightly more GPU time. The order changed
when we measured the time the caller waited on a busy server.

| Mean time per call | CUDA 12.1 | CUDA 12.9 | CUDA 13.5 |
|:--|--:|--:|--:|
| GPU busy (ms) | 8.646 | 8.675 | 8.696 |
| Wall clock (ms) | 13.547 | 13.340 | 13.497 |

We used five sequences of 36–172 residues. We gave equal weight to final
attention, hidden states and logits from both checkpoints. We averaged per-input medians across two runs in opposite
order. We synchronized every call and measured GPU activity in separate
batches using CUDA.jl's profiler. With `gpu_math = :pytorch`, GPU time
averaged 8.638 ms on CUDA 12.1 and 8.667 ms on 12.9. Both matched
the PyTorch reference. For routine use, let CUDA.jl select the toolkit.

## Limit the work to what you need

Load the model once. Calling `ProtBERT.attentions(enc, sequence; layer = 30)`
stops when the final attention probabilities are available. It skips
the last value projection, the last feed-forward block and the token
prediction head. Use `encode` when you also need final hidden states.
It retains only your requested intermediate results.

Attention memory grows quadratically with sequence length. For example,
one Float32 attention map for all 16 heads of a 1,024-token sequence
takes 64 MiB before temporary arrays. A padded batch uses its longest
member's token count for all members. Grouping sequences of similar
length can reduce the cost of padding.

Both checkpoints have 40,000 learned positions. Subtracting the start
and end tokens leaves at most 39,998 residues. Available memory usually
sets a much lower practical limit. ProtBERT rejects sequences exceeding
the learned limit. It does not silently truncate or split the sequence.

## Reuse results

The caller can provide a bounded cache for repeated inputs.

```julia
using ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert_bfd)
cache = ProtBERT.OutputCache(64 * 1024^2)
batch = ProtBERT.tokenize(["MKTAY", "HCW"])
a = ProtBERT.attentions(enc, batch; layer = 30, cache)
b = ProtBERT.attentions(enc, batch; layer = 30, cache)
empty!(cache)
```

The limit covers retained tensor data, counted conservatively. Older
entries leave first in insertion order. Cropped attention requests cache
the full probabilities before slicing. Treat the shared arrays and
parameters as read-only. Clear the cache after any mutation.

The key includes checkpoint and tokenizer identity, parameter instance,
tokens, positions, types, key masks, residue mapping, lengths, requested
outputs, precision and device. It also distinguishes CPU BLAS provider and
thread settings, or CUDA math and projection layout. Without a cache each
call recomputes its outputs.

## Record the settings

```julia
enc.files.identity
ProtBERT.numerical_profile(enc)
```

Both checkpoints use Float32, 30 encoder layers, 1,024 hidden features,
16 attention heads and 4,096 intermediate features. The network uses the
error-function form of GELU and a LayerNorm epsilon of `1e-12`.

Floating-point addition depends on the order of operations. Different
libraries, batch shapes, thread counts and even array layouts can give
slightly different values. In a reference experiment, repeating the same
PyTorch forward three times produced identical outputs at fixed settings.
Changing the padding could shift ordinary ProtBERT logits at padded
queries by up to `1.28e-4`. Compare valid positions first and use the
same settings when exact reproduction matters.

## CPU settings

The pretrained loader decides once per encoder. If the optional
[`MKL_jll` extension](installation.md#Optional-CPU-acceleration) is loaded
on a supported machine, it checks the encoder and uses MKL. The tested
setup is Linux x86-64, AVX-512 SKX and MKL_jll 2022.2.0+0. Without those
prerequisites, omitting `cpu_math` uses Julia's active BLAS, typically
OpenBLAS. Another package importing the compatible `MKL_jll` can also
activate this extension. Inspect the result with [`ProtBERT.cpu_math`](@ref).

```julia
using MKL_jll, ProtBERT
enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = :cpu)
ProtBERT.cpu_math(enc)                       # :torch_mkl on the tested Xeon
ProtBERT.numerical_profile(enc).blas_threads # 4
```

- Use `cpu_math = :auto` to **require** the verified setup. Missing
  prerequisites raise an error.
- Use `cpu_math = :default` for Julia's active BLAS even if MKL is loaded.
- The expert option `cpu_math = :torch_mkl` requires the same hardware and
  MKL build and skips the tensor checks.

Automatic verification uses `data/cpu_reference.toml` to check the checkpoint
revision and 18 tensor digests from independent PyTorch runs on three inputs.
**A failed comparison always stops loading.** Reuse the encoder to avoid repeating
this work. Loading the optional library later leaves existing encoders
unchanged.

ProtBERT calls MKL directly and limits each product to four threads. The
previous setting is restored after the call. It leaves the application's
BLAS provider unchanged. The separate [MKL.jl](https://github.com/JuliaLinearAlgebra/MKL.jl)
package changes Julia's BLAS provider for the whole process. This
extension only needs `MKL_jll`.

## NVIDIA GPU settings

For normal use, load CUDA.jl and pass `device = :gpu`. CUDA.jl selects
a compatible toolkit and provides the compiler and math libraries through
Julia's binary packages. Use `ProtBERT.numerical_profile(enc)` to record
the runtime, compiler and chosen arithmetic.

**To reproduce our PyTorch 2.4.1+cu121 reference run, use CUDA 12.1 and
`gpu_math = :pytorch`.** The option changes the GELU formula and leaves
the toolkit and Julia preferences alone. CUDA 12.9 with the same option
also matched all 1,696,576 checked values on the A40. CUDA 13.5 changed
the rounding of the error function even with that option.

With NNlib's default formula, CUDA 12.1 and 12.9 returned identical
tensors for the five timed inputs. The largest logit difference from
PyTorch was `6.72e-5`. The reference formula matched PyTorch exactly
on those inputs with either toolkit.

Keep the default `:native` for routine use. On CUDA 13.5, switching
only the formula to `:pytorch` made one masked probability in ordinary
ProtBERT differ by `4.40e-6` from the reference, above its `4.19e-6`
test limit. The largest error on that input with `:native` was `1.70e-6`.
Both predicted the same top residue.

To check both configurations from a checkout, run these commands from
the package directory. The first uses the current compatible packages.
The second runs in a temporary project with CUDA.jl 6.6.0 and requests
CUDA 12.1 through [CUDA.jl's toolkit preference](https://cuda.juliagpu.org/stable/installation/overview/#Specifying-the-CUDA-version).
It starts a fresh Julia process before checking the reference tensors.

```sh
julia --startup-file=no test/integration/run.jl gpu
julia --startup-file=no test/integration/run.jl gpu-reference
```

The reference test uses the following encoder settings.

```julia
using CUDA, ProtBERT
CUDA.math_mode!(CUDA.PEDANTIC_MATH)
enc = ProtBERT.load_pretrained(:prot_bert_bfd; device = :gpu, gpu_math = :pytorch)
ProtBERT.numerical_profile(enc)
```

Both formulas evaluate the error-function GELU. NNlib's default
`:native` divides by `sqrt(2f0)`. PyTorch multiplies by the rounded
reciprocal `0.70710677f0`. The two expressions can round differently.
The CUDA toolkit also determines how `erf` rounds.

On 835,584 first-layer inputs saved from PyTorch, changing only the
scaling expression changed GELU by at most `2.38e-7`. With the same
multiplication, changing CUDA 12.1 to 13.5 changed GELU by at most
`4.77e-7`. The embedding output and first attention matched exactly.
The first rounding differences appeared in the feed-forward block
and accumulated through later layers.

### How large are the differences?

Each cell gives the **largest absolute difference** from strict
PyTorch GPU on the same inputs. We tested short sequences, a padded
batch, a held-out example and a 172-residue sequence with three masks.
The Julia GPU rows used CUDA 13.5. Logits cover all token positions,
including padding.
Probabilities cover only masked residues. The second row for each model
compares PyTorch's own CPU and GPU results.

| Model and comparison | Final hidden state | Final attention | Logits | Masked probabilities |
|:--|--:|--:|--:|--:|
| BFD, Julia native GPU | 1.47e-5 | 1.78e-5 | 3.17e-5 | 5.14e-7 |
| BFD, PyTorch CPU | 1.56e-5 | 1.94e-5 | 3.56e-5 | 1.21e-6 |
| ProtBERT, Julia native GPU | 9.21e-6 | 3.28e-6 | 7.53e-5 | 1.74e-6 |
| ProtBERT, PyTorch CPU | 1.09e-5 | 2.80e-6 | 7.12e-5 | 1.91e-6 |

The largest logit difference came from an unmasked position in the
long example. At the three masks, ordinary ProtBERT's logits differed
by at most `2.23e-5` and its probabilities by at most `9.54e-7`. Both
models gave the same top predictions as PyTorch at each mask.

These differences are comparable to PyTorch's CPU–GPU differences.
Some are larger for ordinary ProtBERT. One Float32 step at 1 is about
`1.19e-7`. Rounding can accumulate across layers. Repeating a fixed
PyTorch run produced identical values. The CUDA 12.1 reference test with
`:pytorch` gave **zero for all four maxima** for both models.

### Projection layout

Keep `projection_layout = :column_major` for the original Rostlab files
and for training. If the comparison involves a contiguous row-major
PyTorch export, `projection_layout = :row_major` repacks projections
once on the GPU. It preserves the same logical weights and tied decoder.
The layout affects the order of additions in cuBLAS.

## What was measured

Both checkpoints were compared with the eager masked-language-model
implementation from Transformers 4.44.2 and PyTorch 2.4.1.
The checked four-thread MKL profile on an Intel Xeon Silver 4316 matched
205,980 selected Float32 values per model bit for bit. On an NVIDIA A40,
CUDA 12.1 with `gpu_math = :pytorch` matched 1,696,576 values across both
models, including masked-token predictions. Each comparison used the
corresponding device's reference.

These results apply to the tested inputs and numerical settings. The
native GPU and OpenBLAS settings can produce the differences described
above. Other CPU architectures, accelerators, precisions or sequence
lengths need separate validation.
The [validation report](validation.md) lists measured differences,
tolerances, hardware, training checks and timings.

## Benchmark a change

The CPU benchmark on each pull request compares the base and proposed
commits on the same runner. It measures tokenization and a single
full-width encoder layer with locally initialized weights. Look for
**CPU benchmarks** in the GitHub Actions summary.

The separate pretrained workflow times the full models at 16, 64 and
256 residues. To repeat those measurements from the package root with
Julia 1.12 or later, run

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark benchmark/inference.jl cpu prot_bert_bfd
julia --project=benchmark benchmark/inference.jl cpu prot_bert
```

These are timings on your hardware. They use the default CPU backend
and report loading, first calls and warmed medians separately. The
comparisons with PyTorch above used the verified MKL configuration.
