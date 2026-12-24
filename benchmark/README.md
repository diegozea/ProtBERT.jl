# Benchmark ProtBERT

Use Julia 1.12 or later from the package root. Install the benchmark
dependencies once.

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
```

## Pull requests

[CI](../.github/workflows/CI.yml) uses
[AirspeedVelocity](https://github.com/MilesCranmer/AirspeedVelocity.jl)
to run [the same benchmark script](ci.jl) on the base and head commits.
The job summary shows time and memory for tokenization and one encoder
block at 32 and 128 residues. The block keeps the original layer widths
and uses a fixed random seed. It computes attention and logits without
downloading weights. To run it on the current checkout, use

```sh
julia --project=benchmark -e 'using BenchmarkTools; include("benchmark/ci.jl"); display(median(run(SUITE)))'
```

This comparison can reveal regressions. Hosted runners vary, so CI does
not enforce a speed threshold. Use the original weights for end-to-end
measurements and numerical checks.

## Full inference

The [pretrained workflow](../.github/workflows/Pretrained.yml) runs on
demand, weekly and on version tags. Its CPU job reuses the checkpoints
from the numerical tests and reports all six timings in the job summary.

```sh
julia --project=benchmark benchmark/inference.jl cpu prot_bert_bfd
julia --project=benchmark benchmark/inference.jl cpu prot_bert
julia --project=benchmark benchmark/inference.jl gpu prot_bert
```

Each command loads one [original checkpoint](../docs/src/installation.md)
and measures final attention at 16, 64 and 256 residues. The GPU command
requires a functional NVIDIA device. The script separates loading and
first calls from five warmed samples. It synchronizes the GPU after each
inference and reports Julia allocations in bytes.

## PkgBenchmark

The [PkgBenchmark entry point](benchmarks.jl) measures CPU attention
and masked logits at two lengths. It holds both models in memory.
Populate the cache before running this suite offline.

```sh
julia --project=benchmark -e 'using ProtBERT; foreach(ProtBERT.checkpoint_files, (:prot_bert_bfd, :prot_bert))'
julia --project=benchmark -e 'using BenchmarkTools; include("benchmark/benchmarks.jl"); display(run(SUITE))'
```

Keep model revisions, thread counts and arithmetic settings fixed.
Check [numerical agreement](../docs/src/validation.md) before comparing speed.
