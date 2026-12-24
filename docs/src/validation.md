# Validation results

We compared both Rostlab checkpoints with independently executed Hugging Face
models. **Bitwise agreement applies to the hardware, inputs and library
versions we tested.** OpenBLAS and the default GPU settings can round
differently. See [Performance and reproducibility](numerics.md) for advice
on choosing a backend.

## Repeat the checks

From the package root, run the ordinary suite without downloading weights.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

For tests with real weights, choose one of the following commands with
Julia 1.12. Each creates a temporary Julia environment and reuses the Hub
cache. Both original checkpoints together take about 3.37 GB. Allow space
for an additional converted model during the CPU archive check.

```sh
julia --startup-file=no test/integration/run.jl cpu
julia --startup-file=no test/integration/run.jl mkl
julia --startup-file=no test/integration/run.jl gpu
julia --startup-file=no test/integration/run.jl gpu-reference
```

- `cpu` and `gpu` compare individual Float32 values to the independent
  results in `test/fixtures/pretrained/` using the tolerances below.
- `mkl` also verifies full tensors against `data/cpu_reference.toml`.
- `gpu-reference` selects CUDA 12.1 in the test environment. It checks
  both projection layouts against `test/fixtures/pretrained/projections.tsv`.
- All profiles except `mkl` reopen the weights offline and run a Lux
  update on a private copy. The tests run entirely in Julia.

## What the tests cover

The [inference](inference.md) and [training examples](training.md)
run as doctests with small models. The pretrained checks reuse the same
functions for padding, attention shapes, mask positions and training.
On 2026-12-23, the CPU and NVIDIA A40 tests both predicted K for the
masked third residue in `MKTAY`. Changing an expected attention shape in
a disposable copy made Documenter fail at that example.

The same day, regenerating both 496-row inventories from the original
weight files produced byte-for-byte matches. Saving and reopening each
JLD2 archive preserved all 490 distinct arrays. Changing one expected
CPU checksum in a relocated copy made automatic MKL verification reject
the model. For both checkpoints, on 1VII and a padded batch, each of
two CPU training steps matched the saved PyTorch loss and all 490
gradient and updated parameter arrays bit for bit.

### Extension checks on 2026-12-24

The ordinary suite passed in separate checkouts on Julia 1.10.12
(502 checks), 1.12.7 (504) and 1.13.0 (504). The 1.12.7 run started
with an empty user depot. All three ran without Python on the search
path and left the model cache untouched.

We tested both original checkpoints on Linux x86-64 with Julia 1.12.7.
The CPU was an Intel Xeon Silver 4316. All GPU tests ran on NVIDIA A40
hardware with scalar indexing disabled.

| Arithmetic | Runtime | Pretrained checks | Comparison |
|---|---|---:|---|
| CPU, default BLAS | OpenBLAS | 56/56 | Elementwise tolerances and archive round trip |
| CPU, four threads | MKL_jll 2022.2.0+0 | 52/52 | Verified PyTorch tensor hashes |
| GPU, native | CUDA.jl 5.11.3, CUDA 13.2 | 64/64 | Elementwise tolerances |
| GPU, native | CUDA.jl 6.6.0, CUDA 13.5 | 64/64 | Elementwise tolerances |
| GPU, PyTorch operation order | CUDA.jl 6.6.0, CUDA 12.1 | 196/196 | Includes bitwise checks on both weight layouts |

Each GPU setup also passed 20 checks on sums used for bias gradients
and two on cuBLASLt handle cleanup. These tests cover two failures that
full-size predictions alone did not reveal. One to three channels could
lead to a zero group count. A handle cleanup error on CUDA.jl 5 could
appear only at process exit, after the numerical tests passed.

With CUDA 12.1 and `gpu_math=:pytorch`, we repeated ProtBert-BFD on 1CRN
and 1UBQ with the caller's CUDA math mode set to default, fast and
pedantic in turn. All 18 comparisons of the complete final hidden states,
attention and logits matched the recorded PyTorch tensors bit for bit.
The caller's math mode stayed unchanged.
The [fine-tuning example](training.md) also passed the eight CPU and
nine reference GPU checks using the original ProtBert-BFD weights.

### CUDA toolkit checks on 2026-12-23

The ordinary suite passed 500 checks on Julia 1.10.12, then 502 each on
1.12.7 and 1.13.0. On 1.12.7 with GPUs hidden, the CPU tests passed
51 pretrained and 5 Lux checks, plus 47 inference checks with MKL.

On the NVIDIA A40 with Julia 1.12.7 and CUDA.jl 6.6.0,
the `gpu` job used CUDA 13.5.0 and compiler 13.5.37. It passed 59 pretrained checks
and 6 Lux update checks. The `gpu-reference` job requested 12.1.0,
used compiler 12.1.105 and passed 191 pretrained checks and 6 Lux
update checks. Both used strict Float32 math and disabled scalar indexing.
The default job passed the same 59 inference and 6 update checks on
Julia 1.13.0 with CUDA 13.5. No package code selects a toolkit or
downloads a separate compiler.

Against the full saved PyTorch tensors the default passed 92 checks
on CUDA 13.5. With `gpu_math=:pytorch`, both CUDA 12.1 and CUDA 12.9
(compiler 12.9.86) passed all 106 checks and reproduced all 1,696,576
checked values exactly across both checkpoints. The first-layer test
covered another 835,584 GELU values. The [rounding measurements](numerics.md)
explain why the formula alone is insufficient on CUDA 13.5.

A separate control ran both GELU formulas on the same 300 masked
probabilities. Both formulas passed on 12.1 and 12.9. Only `:pytorch`
matched all 300 exactly on each. The default on 13.5 passed.
With `:pytorch` on 13.5, one ordinary ProtBERT probability was
`0.18922377` versus `0.18922816` in the singleton reference.
The difference of `4.39584e-6` exceeded
`4e-6 + 1e-6 * abs(reference)` at that position. The control reported
35 passes and one failure. All top choices agreed.

A relocated CUDA 12.1 installation without a Python executable on the
search path passed all 20 checks using cached weights.
Both GPU settings passed explicit three-stream checks on both encoders.
With CUDA 12.1 and 12.9, two full Lux updates on each pretrained
encoder reproduced the PyTorch losses, gradients and updated parameters.

The [toolkit timings](numerics.md)
use 1VII, 1CRN, 1PGA, 1UBQ and tag0137 with both checkpoints.
We timed final attention, hidden states and logits separately on the
same A40 in two orders, after warm-up. With `:native`, the mean of
the medians of GPU activity was 8.646 ms per call on 12.1, 8.675 ms
on 12.9 and 8.696 ms on 13.5. We measured wall time with a GPU
synchronization and profiled separate batches of five calls.

Earlier reports below used CUDA 13.5 with a separately loaded CUDA
12.1 error function for reference runs. That implementation has been
removed. The current equivalent on the tested inputs uses the CUDA
12.1 toolkit and `gpu_math=:pytorch`.

### Packaging and portability

On 2026-12-22, a standalone Julia 1.12.7 project loaded both checkpoints
with no Python executable on the search path. A separate fresh depot
passed the ordinary suite. The optional MKL comparison also passed on
Julia 1.10.12 and 1.13.0. All three used IntelOpenMP_jll 2023.2.0+0 with
MKL_jll 2022.2.0+0.

On 2026-12-21, CoverageTools 1.4.2 reported 74.5% line coverage of
`src` for the ordinary tests. Including `ext` gave 52.9% for the ordinary
suite and 92.2% with the CPU, MKL and CUDA reference profiles. These
historical estimates include backend code the ordinary suite cannot run.
The manual and doctests passed on all three Julia versions. A simulated
Git checkout with `core.autocrlf=true` preserved the tokenizer files byte
for byte. The macOS and Windows jobs still need hosted runs.

## Reference implementation and data

The reference used [Transformers 4.44.2](https://github.com/huggingface/transformers/tree/174890280b340b89c5bfa092f6b4fb0e2dc2d7fc/src/transformers/models/bert)
with the unmodified eager `BertForMaskedLM` and `BertTokenizer`,
Python 3.11.2, PyTorch 2.4.1+cu121 and NumPy 1.26.4. CPU and GPU
comparisons used their respective upstream outputs.

Each original binary contains 1,684,058,277 bytes. The two repositories
have identical configuration and tokenizer metadata. The package includes the file
digests in `data/checkpoints.toml` and conversion inventories in `data/`.
A separate
PyTorch process confirmed every one of the 490 unique destination array
hashes per checkpoint and both aliases. The decoder shares its table
with the input embedding. The masked language model omits the four
original pooler and next-sentence classifier tensors. Every parameter
required by that model was present.

| Repository | Revision | Weights SHA-256 |
|---|---|---|
| Rostlab/prot_bert_bfd | `6c5c8a55a52ff08a664dfd584aa1773f125a0487` | `89a5b439bde4df5e6b09a7e568066a66eabacb69cbca6cbae59e98f9756db804` |
| Rostlab/prot_bert | `7a894481acdc12202f0a415dd567f6cfdb698908` | `6ea3edd26cfefc3111176100ee2a027ed510f9c86b63e5b53a2a050b59f2af9d` |

The original comparison used Julia 1.12.7, Lux 1.33.0, LuxCore 1.5.5,
NNlib 0.9.62 and CUDA.jl 6.6.0. The CPU was an Intel Xeon Silver 4316
with four BLAS threads. The NVIDIA A40 had 46,068 MiB and compute
capability 8.6. Julia used CUDA runtime 13.5.0, compiler 13.5.37,
cuBLAS 13.10.0, system driver 535.261.03 and cuDNN 9.28.0. The GPU
tests disabled scalar indexing, asserted device residency and requested
pedantic Float32 matrix multiplication. PyTorch ran separately with
CUDA 12.1, cuDNN 9.1 and TF32 disabled.

## Exact comparisons

### CPU matrix products

On Linux x86-64 with AVX-512, `cpu_math = :auto` selected four-thread
MKL_jll 2022.2.0+0 and verified 18 independent PyTorch hashes per model.
The underlying arithmetic is also selectable as `:torch_mkl` without the
load-time comparison. On this host the resulting profile reproduced
205,980 of 205,980 selected Float32 values per model, including masked
probabilities, the padded batch and a held-out sequence.

Further tests matched 156 independent tensor hashes across both checkpoints,
four proteins and nine padded lengths per checkpoint at each of four
ambient thread counts. A larger CPU sweep matched 8,456,072 values.
An earlier implementation inherited the application's BLAS thread count.
Running the same projection with one, two or eight threads changed
checked outputs. The fixed four-thread selection scopes each MKL call
to avoid changing the caller's BLAS configuration. Default OpenBLAS
still rounds differently.

On 2026-12-22 both checkpoints also passed the 46 pretrained CPU checks
with `MKL_jll` loaded and `cpu_math` omitted. We tested the extension
both before and after importing ProtBERT. The active BLAS provider and
thread count were unchanged. With no extension or with MKL_jll 2025.2.0+0,
omitting the keyword retained Julia's BLAS and an explicit `:auto` request
failed. In a disposable checkout, changing one expected digest caused
both automatic and explicitly verified loads to fail.

### CUDA projection layouts

On the NVIDIA A40, CUDA 12.1 reference math reproduced all
1,696,576 tested Float32 values across the two models including intermediate
states, full and cropped directional attention, final hidden states,
logits and masked probabilities. The checks also covered the CUDA
softmax implementation at 14 input widths up to 1,025 tokens, including
padding. A separate comparison checked 62 padded-batch tensor digests,
including all 30 attention layers.

The two original checkpoints also matched the corresponding reference
on 56- and 76-residue sequences with `:column_major` and `:row_major`
projection layouts. All 48 tensor digests matched. The 97 checks in
this experiment included output residency and distinct cache entries.

Two exports of ProtBert-BFD contained 490 equal named parameters, but
181 arrays had different strides. For the shorter input, the first
query projection differed by up to 1.91e-6 and cropped final attention
by 2.56e-6. Making the original matrices contiguous in PyTorch reproduced
the repacked version exactly. In Julia the layout changes the in-memory
storage and the corresponding cuBLAS transpose operation. A small
synthetic layer passed 20 gradient checks across both layouts with
a single sequence and a padded batch. The full training comparisons
used the original layout.

### Native GPU rounding on the same inputs

In a fresh A40 comparison on 2026-12-22, the native path passed all
92 tolerance, consistency and device checks. The reference profile passed
106 checks including exact agreement for 848,288 values per checkpoint.
The table reports maximum absolute differences from the strict PyTorch
GPU reference for the singleton, padded and held-out examples. Padded
queries are included. Each CPU row uses PyTorch on the same examples.

| Model | Compared with PyTorch GPU | Final hidden | Final attention | Logits | Masked probabilities |
|---|---|---:|---:|---:|---:|
| ProtBert-BFD | Julia native GPU | 1.4707e-5 | 1.7822e-5 | 3.1710e-5 | 5.1409e-7 |
| ProtBert-BFD | PyTorch CPU | 1.5646e-5 | 1.9401e-5 | 3.5644e-5 | 1.2144e-6 |
| ProtBERT | Julia native GPU | 9.2089e-6 | 3.2783e-6 | 3.5048e-5 | 1.7434e-6 |
| ProtBERT | PyTorch CPU | 6.1989e-6 | 2.7120e-6 | 3.0398e-5 | 1.4603e-6 |

We also ran the original Hugging Face model on CPU and GPU on a
172-residue sequence (the upstream `tag0137` example) with positions
2, 86 and 171 masked. The full logits matched an earlier independent
export for every model and device. The verified MKL and the matched GPU profile
settings reproduced both devices' respective hidden states at layers
0, 1, 15 and 30, attention at layers 1 and 30, all 5,220 logits and
all 90 masked probabilities bit for bit.

| 172 residues | Compared with PyTorch GPU | Final hidden | Final attention | All logits | Logits at masks | Masked probabilities |
|---|---|---:|---:|---:|---:|---:|
| ProtBert-BFD | Julia native GPU | 1.5497e-6 | 2.2054e-6 | 1.2398e-5 | 1.2398e-5 | 3.1292e-7 |
| ProtBert-BFD | PyTorch CPU | 2.0117e-6 | 2.9206e-6 | 1.6212e-5 | 5.2452e-6 | 3.6508e-7 |
| ProtBERT | Julia native GPU | 7.8678e-6 | 2.8461e-6 | 7.5340e-5 | 2.2292e-5 | 9.5367e-7 |
| ProtBERT | PyTorch CPU | 1.0878e-5 | 2.8014e-6 | 7.1168e-5 | 3.4809e-5 | 1.9073e-6 |

The largest logit difference was outside the masked positions. Every
native logit passed the original limit `7e-5 + 1e-5 * abs(reference)`.
All three top predictions agreed across devices and arithmetic settings
for both checkpoints. The [manual](numerics.md)
reports the maximum of the two tables for each output.

The maximum native differences for cropped attention on the four complete
proteins were `1.68e-6` for BFD and `3.10e-6` for ordinary ProtBERT. The
first attention was exact for the masked inputs. The first hidden block
differed by up to `9.54e-7` for BFD and `4.77e-7` for ordinary ProtBERT.
Only GELU changed between the two Julia settings.

We separately replayed first-layer GELU on 835,584 values captured from
PyTorch for a masked batch and 1UBQ with each checkpoint. The matched
profile reproduced every bit. With native arithmetic, 104,761 outputs
differed, by at most `4.77e-7`. At fixed GPU `erf`, the choice of division
or multiplication by the reciprocal affected 40,942 outputs (maximum
`2.38e-7`). At fixed multiplication, switching the GPU `erf` affected
82,979 outputs (maximum `4.77e-7`). The counts overlap.
See [the calculation and GPU settings](numerics.md).

### Cache, downloads and portability

On 2026-12-18, Julia 1.12.7 and HuggingFaceApi.jl 0.2.0 retrieved all
ten pinned files from an empty Hub cache. Each model ran in a fresh
depot with ProtBERT installed independently and no Python executable
available. Offline reuse passed the 36 CPU tensor digest checks and the
97 CUDA checks. Both native JLD2 bundles loaded with only their metadata
alongside them and produced bit-identical logits.

Tests distinguished checkpoint, token sequence, token types, key masks,
positions, projection layout and requested outputs in a shared cache.
Parameters, selected hidden states, attention and logits stayed in GPU
memory when requested. Both models also passed direct Lux setup and
application checks.

## Hardware coverage

We tested both checkpoints on an Intel Xeon Silver 4316 CPU and two
NVIDIA A40 GPUs. We have not tested Apple Metal, AMDGPU, oneAPI or OpenCL
with ProtBERT.jl. See [GPU setup](installation.md#Use-a-GPU) for device
selection and the experimental Metal example.

We also ran both models on JLArrays, which exercises GPU array operations
on the CPU. With scalar indexing disabled, both checkpoints passed the
selected comparisons for valid query positions. For ordinary ProtBERT,
some values exceeded tolerance at padded positions and in a separate
comparison of intermediate layers.

A separate Reactant experiment met its elementwise limits for all seven
held-out tensors per model and backend on CPU and CUDA. These checks
do not establish parity on other GPUs or ARM CPUs.

## Original Float32 comparisons

These tables describe the initial validation before adding the optional
settings above. The initial CPU and GPU paths used their respective
default math libraries.

### Inputs and tolerances

One sequence contained a masked and a rare residue and reappeared as
the first member of a padded batch. A distinct twelve-residue sequence
with two masks was held out. The 12 reference exports included token IDs,
masks, token types, absolute positions, residue mapping, embeddings,
hidden layers 1, 15 and 30, attention layers 1 and 30, cropped attention,
logits and probabilities. The text exports retained nine significant
digits for Float32 and seventeen for Float64. The manifests recorded
SHA-256 digests, array axes and C-order serialization.

The comparison applied `abs(actual - reference) <= atol + rtol * abs(reference)`
at every element. Valid-query budgets were set from CPU versus A40
variability in the independent upstream runs. The reference itself
differed by up to 3.57e-5 for masked-language-model (MLM) logits and
1.94e-5 for late attention.


| Output | Absolute | Relative |
|---|---:|---:|
| Token metadata | 0 | 0 |
| Embedding output | 2e-6 | 1e-6 |
| First hidden state | 8e-6 | 2e-6 |
| First attention | 1e-5 | 2e-6 |
| Hidden states 15 and 30, final attention including crop | 3e-5 | 1e-5 |
| MLM logits | 7e-5 | 1e-5 |
| Masked probabilities | 4e-6 | 1e-6 |
| MLM on identical supplied hidden state | 1e-5 | 3e-6 |

Padding hides keys. Padded **queries** can still attend to visible keys.
In PyTorch, repeating batch members and adding right padding changed
ordinary ProtBERT logits at padded positions by up to 1.28e-4, versus
2.77e-5 at valid queries. Additional absolute allowances applied only to
padded queries at layer 30 and their logits. They equal the largest
observed upstream-only variation for each output and checkpoint.

| Model | Padded final hidden | Padded final attention | Padded logits |
|---|---:|---:|---:|
| BFD | 1.82e-5 | 2.42e-5 | 4.46e-5 |
| Ordinary | 1.32e-5 | 3.28e-6 | 1.28e-4 |

The BFD padded attention was also checked against a complete Float64
upstream reference. Comparing every encoder block helped separate
accumulated error from differences in the final transformation. With
identical CPU input hidden states the Julia and reference MLM heads
differed by at most 5.73e-6. The upstream head alone moved padded
logits by up to 9.68e-5 when given slightly different hidden states.

### Measured numerical agreement

Maximum absolute errors below include singleton, padded and held-out
inputs. Token IDs, masks, positions, types, lengths and residue mappings
agreed exactly. Cropping preserves directional values per head. The
masked prediction comparison included all 30 vocabulary entries.

| Model | Julia vs Torch | Embeddings | Final hidden | Final attention | Cropped | MLM logits | Masked probabilities | Same-input MLM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prot_bert_bfd | CPU | 7.15e-07 | 4.07e-05 | 5.51e-05 | 4.35e-06 | 9.57e-05 | 1.24e-06 | 3.81e-06 |
| prot_bert_bfd | GPU | 9.54e-07 | 2.29e-05 | 2.84e-05 | 5.6e-06 | 5.05e-05 | 9.61e-07 | 2.86e-06 |
| prot_bert | CPU | 4.77e-07 | 1.13e-05 | 3.04e-06 | 3.04e-06 | 9.68e-05 | 2.65e-06 | 5.72e-06 |
| prot_bert | GPU | 4.77e-07 | 9.48e-06 | 4.02e-06 | 2.26e-06 | 2.25e-05 | 2.77e-06 | 1.91e-06 |

| Model | Direct Julia CPU/A40 final hidden | Final attention | MLM logits | Masked probabilities |
|---|---:|---:|---:|---:|
| prot_bert_bfd | 3.34e-05 | 4.61e-05 | 8.08e-05 | 1.08e-06 |
| prot_bert | 1.45e-05 | 4.26e-06 | 0.000104 | 3.16e-06 |

Three consecutive upstream evaluations at fixed inputs, weights, batch
shape and settings produced bitwise-identical logits, final hidden states
and final attention on CPU and on A40 for both models. Changes between
batch shapes or processors reflect arithmetic differences under changed
conditions.

## Training evidence

See [Training and fine-tuning](training.md) for the public API.
On Julia 1.12.7, the same layers were exercised in 22 two-step experiments
per device with full and head-only training, including a 172-residue
sample. Per device all 44 losses, the logits, 19,620 active gradient
tensor hashes and 19,620 post-update tensor hashes matched the upstream
implementation bit for bit. Training used the four-thread MKL profile
on CPU and CUDA 12.1 reference math on A40.

- Ten consecutive Lux updates verified 9,800 gradient tensors and 9,800
  updated tensors per device, including the first two 1UBQ steps.
- A 24-step CPU comparison on 1UBQ covered both models. All 980 final
  parameter digests and 42 timed losses matched PyTorch.
- At a learning rate of 0.001, a separate fused gradient descent rule
  reproduced PyTorch's single rounding using `fma`. Across both models
  and scopes, all 1,980 gradients and 1,980 updated tensors per device
  matched. Ordinary CPU `Optimisers.Descent` may round twice.
- A separate reference-order Adam rule with a rate of 0.0005, fresh
  moments and 1VII inputs reproduced two PyTorch steps per device.
  All 1,980 gradient tensors, 1,980 updated tensors and 1,980 tensors
  for each moment matched. The ordinary `Optimisers.Adam` rule uses
  a different operation order.

The fused and reference-order optimizer rules were development
experiments. Neither rule is required by the package. These results
apply to the tested inputs, settings and updates. They measure numerical
reproduction and provide no estimate of the biological accuracy of a
fine-tuned model.

Custom derivatives through hidden states, attention and logits matched
independent upstream gradients for both checkpoints. The word table
received contributions from both input lookup and output decoding.
Separate tests covered snapshot identity, cache separation, freezing,
saving and resuming a Julia optimizer. The standalone training run did
not need an installed Python executable or a structure-scoring package.

## Timings

### Warmed comparisons with PyTorch

The 2026-12-22 comparison covered 24 cases per device across hidden
states, attention and logits, two checkpoints and four inputs (1VII, 1CRN,
1PGA and 1UBQ). Every measured tensor matched the same-device reference.
The table sums four per-input medians for residue-only last-layer
attention in milliseconds. There were three warm-ups and 10 paired
measurements on the CPU or 30 on the GPU. Loading and compilation
were excluded. Julia used checked MKL or the matched GPU profile.

| Model | Device | Julia | PyTorch | PyTorch time / Julia time |
|---|---|---:|---:|---:|
| ProtBert-BFD | CPU | 438.64 | 472.38 | 1.077× |
| ProtBert-BFD | A40 | 34.51 | 73.78 | 2.138× |
| ProtBERT | CPU | 457.28 | 493.57 | 1.079× |
| ProtBERT | A40 | 34.21 | 70.60 | 2.064× |

Repeating the same experiment in fresh processes gave the following
attention measurements. Each output again matched the reference.

| Model | Device | Julia | PyTorch | PyTorch time / Julia time |
|---|---|---:|---:|---:|
| ProtBert-BFD | CPU | 438.11 | 470.45 | 1.074× |
| ProtBert-BFD | A40 | 35.05 | 74.25 | 2.118× |
| ProtBERT | CPU | 458.49 | 493.51 | 1.076× |
| ProtBERT | A40 | 34.46 | 71.65 | 2.079× |

A separate A40 experiment compared `:native` with the matched GPU profile directly
in two fresh processes. For every checkpoint, workload and input we
alternated which setting ran first over 40 pairs. We excluded both times
when either call compiled, leaving 1,918 of 1,920 pairs. We averaged the
two order-specific medians per sequence, then summed over sequences.
Every timed call repeated its own warmed tensor digest. The native sums
were 0.28–0.51% longer. In a separate OpenBLAS comparison, Julia needed
1,009.55 ms against Python's 611.68 ms for BFD and 1,096.74 ms against
686.40 ms for ordinary ProtBERT. The repeat with OpenBLAS took
1,010.04 ms against 637.08 ms for BFD and 1,176.71 ms against 615.30 ms
for ordinary ProtBERT.

A separate 76-residue comparison included tokenization and excluded
compilation and model loading. BFD took 9.45 ms in Julia versus 20.21 ms
in Python on the A40. The matched MKL comparison measured 223.24 ms
versus 225.99 ms. Default Julia CPU math was slower. Paired Julia
measurements before and after the CPU kernel changes reduced the sum
of four BFD attention medians from 471.99 to 446.30 ms. An earlier
scratch-buffer change reduced CPU allocations by 89–91% in warmed
attention calls on the four-core setup.

A full BFD gradient descent step on 1UBQ took 983.82 ms in the standard
Lux loop on CPU and 39.92 ms on A40. Reusing the CPU gradient workspace
and applying a threaded update took 543.95 ms. PyTorch took 550.44 ms
and 54.16 ms, respectively. A head-only CPU step on 1VII took 109.99 ms
in Julia and 99.18 ms in PyTorch.

### Initial measurements before optimization

For the initial implementation, the table below reports synchronized
final-layer residue attention using the median of three warm calls per
length. Peak RSS refers to process memory. Sampled CUDA pool usage
includes retained allocations from earlier work in the process.

| Model | Device | Verified load (s) | First full inference (s) | First inference compilation (s) | L=32 (ms) | L=128 (ms) | L=256 (ms) | Residues/s at L=256 | Process peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prot_bert_bfd | CPU | 24.61 | 4.016 | 3.661 | 340.7 | 684 | 1294 | 197.8 | 4.34 |
| prot_bert_bfd | GPU | 25.78 | 15.64 | 14.3 | 14.17 | 20.91 | 30.88 | 8290 | 4.089 |
| prot_bert | CPU | 26.09 | 3.916 | 3.666 | 329.6 | 652.6 | 1296 | 197.6 | 4.512 |
| prot_bert | GPU | 22.42 | 0.01403 | 1.905e-05 | 13.88 | 21.26 | 29.37 | 8717 | 4.545 |

| Model | Device | Host allocation per warmed L=256 call (MiB) | Used CUDA pool after L=256 (GiB) | Reserved CUDA pool after L=256 (GiB) |
|---|---|---:|---:|---:|
| prot_bert_bfd | CPU | 1317.1 | 0.00 | 0.00 |
| prot_bert_bfd | GPU | 1.4 | 9.84 | 9.88 |
| prot_bert | CPU | 1317.1 | 0.00 | 0.00 |
| prot_bert | GPU | 1.5 | 10.53 | 10.56 |

The ordinary model ran after BFD in the same process, allowing it to
reuse compiled methods. The longest timed sequence here had 256 residues
and used full attention. Practical limits depend on memory. Use the
`benchmark/inference.jl` for current local timings.
