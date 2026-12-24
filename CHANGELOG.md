# Changelog

## 0.1.0 - 2026-12-24

The first release of ProtBERT.jl brings the original ProtBert-BFD and
ProtBERT models to Julia. Inference and training run without Python.

### Added

- Native Lux layers for both Rostlab checkpoints. Run batched inference,
  extract embeddings and attention, or predict masked residues on a CPU
  or NVIDIA GPU.
- Train from scratch or fine-tune the full model or just the masked
  residue prediction head.
- Verified Hub downloads, offline loading and portable JLD2 parameter files.
  [Checkpoint metadata](data/README.md) includes file hashes and the
  mapping from the original weights to the Julia arrays.
- Optional four-thread MKL inference with automatic verification on
  supported CPUs. CUDA uses the active toolkit. The dedicated reference
  test selects CUDA 12.1 and `gpu_math=:pytorch`.
- A [manual](README.md#documentation) with executable examples and
  [validation results](docs/src/validation.md). The manual draws its
  overview from the README and includes the [developer guide](CONTRIBUTING.md)
  and [third-party notices](THIRD_PARTY_NOTICES.md).
- A [GitHub citation](CITATION.cff) for the software with a separate
  reference to the original ProtTrans paper.
- Offline tests for checkpoint integrity, caching, attention and training
  gradients. Linux CI also tests the optional MKL extension. Separate
  pretrained checks compare CPU and CUDA outputs with PyTorch results.
- GitHub Actions for tests, coverage, formatting, citation checks and
  documentation. Codecov and Coveralls receive the combined results from
  all operating systems and Julia versions in the test matrix.
  Pull requests compare [CPU benchmarks](benchmark/README.md)
  with the base commit. The pretrained workflow also times both full models.

### Fixed

- Repeated CPU requests now reuse cached outputs on Julia 1.10.14, where
  reading the BLAS configuration returns a new object each time.
- CUDA gradient reductions could fail for inputs with one to three channels
  when the kernel read four values at a time.
- CUDA.jl 5 and 6 now release cuBLASLt handles using the context API
  supplied by the installed version.
- Checkpoint metadata can be located after moving an installation. Git
  preserves the original tokenizer fixture bytes on Windows.
