# Contributing to ProtBERT.jl

Start from the [package root](README.md) with Julia 1.10 or later.
For a bug report, include a short sequence, a minimal example, the expected
result and the output of `versioninfo()` and `Pkg.status()`. For a numerical
difference include the checkpoint and `ProtBERT.numerical_profile(enc)`.
Use public or synthetic inputs and leave model files out of the report.

## Everyday checks

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test(; coverage=true)'
```

The ordinary suite uses local fixtures, tests portable kernels on the CPU
and runs Aqua and ExplicitImports. It needs no model downloads or GPU.
For a quick run without coverage, use `Pkg.test()` in the package environment.
On x86-64 Linux, CI also checks the optional MKL extension in a temporary
environment. To run that check locally, use
`julia --startup-file=no test/integration/run.jl mkl-test`.
The [pretrained checks](#check-the-original-models) use the original weights
and [independent CPU and GPU results](test/fixtures/pretrained/README.md).

Add a regression test with each fix. For attention, use an asymmetric
sequence so swapping query and key changes the answer. Keep trained
parameters and user data out of the source tree. Record the source,
revision and license of each new fixture or adaptation in the
[third-party notices](THIRD_PARTY_NOTICES.md) and
[attribution file](LICENSES/attribution.toml).

Follow the [Julia style guide](https://docs.julialang.org/en/v1/manual/style-guide/)
and the [local formatter settings](.JuliaFormatter.toml). To apply the
same formatter as CI, use Julia 1.12 in a temporary environment.

```sh
julia -e 'using Pkg; Pkg.activate(; temp=true); Pkg.add(PackageSpec(name="JuliaFormatter", version=v"2.14.12")); using JuliaFormatter; format(".")'
```

## Optional backends

Keep the common Lux model in `src/`. Put methods that need CUDA or
MKL_jll in the corresponding [package extension](https://pkgdocs.julialang.org/v1/creating-packages/#Conditional-loading-of-code-in-packages-(Extensions)).
The [CUDA module](ext/ProtBERTCUDAExt/ProtBERTCUDAExt.jl) includes its
kernels by operation. The [MKL module](ext/ProtBERTMKLExt.jl) scopes
thread settings to each call. Loading the package must leave the
application's BLAS and CUDA settings alone.

Use explicit imports and prefer public interfaces. Before adding a
[low-level call](test/qualified_accesses.txt), check the symbol's owner,
explain why it is necessary and test the supported library versions.
Run the relevant checks below on the actual device.

## Edit the manual

Document public names and add an example. Edit the [README](README.md)
to change the manual's home page. The build copies everything before
`<!-- end-of-docs -->` into `docs/src/index.md`. Keep one marker. The
build skips the README badge block and adapts the offline download link
for Documenter. Put other repository-relative links below the marker.

Edit [CONTRIBUTING.md](CONTRIBUTING.md) to change the developer guide.
The build generates `docs/src/developer.md` and adapts links to the
manual and package files. The manual also reads `THIRD_PARTY_NOTICES.md`
directly. Use absolute upstream links and put local file paths in
backticks there.

Edit the examples directly in [Inference](docs/src/inference.md) and
[Training](docs/src/training.md). The [test helper](test/manual.jl) reads
the named examples for the pretrained tests. Keep `inspect_batch`,
`finetune` and `cpu_sgd` in sync with their callers. Use stable outputs
such as shapes and update counts in doctests. Compare numerical values
to independent reference data in the pretrained tests.

## Build the manual

From the package root, set up the documentation environment and build
the site.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` to preview the manual. The build checks
docstrings, examples and citations without downloading model weights.
To run just the doctests, use the same environment.

```sh
julia --project=docs --startup-file=no -e '
    using Documenter, ProtBERT
    DocMeta.setdocmeta!(ProtBERT, :DocTestSetup, :(using ProtBERT); recursive=true)
    doctest(ProtBERT)'
```

## Check the original models

Use Julia 1.12 and run one profile at a time. The
[test driver](test/integration/run.jl) creates a temporary Pkg environment
and reuses the Hub cache. Allow space for both original checkpoints
(about 3.37 GB) and a temporary converted model for the CPU archive test.

```sh
julia --startup-file=no test/integration/run.jl cpu
julia --startup-file=no test/integration/run.jl mkl
julia --startup-file=no test/integration/run.jl gpu
julia --startup-file=no test/integration/run.jl gpu-reference
```

The `cpu` and `gpu` profiles compare individual outputs with the recorded
PyTorch results. The `mkl` and `gpu-reference` profiles also check bitwise
agreement on the [reference hardware](docs/src/validation.md). Only
`gpu-reference` selects CUDA 12.1. All profiles except `mkl` also reopen
the original weights offline and run a Lux update on a private copy.
Set `JULIA_TEST_COVERAGE=true` to collect coverage.

Investigate the first differing tensor before changing a tolerance.
For performance changes, [benchmark warmed runs](benchmark/README.md)
and report loading and first-call compilation separately.

## Continuous integration

- [CI](.github/workflows/CI.yml) checks the minimum Julia version on Linux,
  stable Julia on Linux, macOS and Windows, formatting, citation metadata
  and the manual. Each test job saves an LCOV report.
- **Coverage** combines the test reports for `src/` and `ext/` across
  platforms. The job summary shows line coverage. Download the
  `combined-coverage` artifact for the merged `lcov.info` file.
  [Codecov](https://codecov.io/gh/diegozea/ProtBERT.jl) uses GitHub OIDC
  and [Coveralls](https://coveralls.io/github/diegozea/ProtBERT.jl) uses
  GitHub's built-in token. Contributors need no upload secrets.
  The README badges track `main`. Pretrained checks report coverage separately.
- On pull requests, AirspeedVelocity compares CPU time and allocations
  with the base commit. Open the **CPU benchmarks** job summary for the
  results. The job needs no weights or write access.
- [Pretrained checks](.github/workflows/Pretrained.yml) run on demand,
  weekly and on version tags. The hosted CPU job times both full models.
  To enable dedicated runners on the default branch, set the repository
  variable `NUMERICAL_PROFILES` to `["cpu","mkl","gpu","gpu-reference"]`.
  Restrict the `mkl-reference` and `cuda-reference` runners to trusted workflows.
- Deployment needs the repository variable `DOCUMENTER_DEPLOY=true` and a
  trusted push to the default branch or a version tag.
  [TagBot](.github/workflows/TagBot.yml) can use a `DOCUMENTER_KEY` secret
  to trigger the [versioned build](https://documenter.juliadocs.org/stable/man/hosting/).
- [Dependabot](.github/dependabot.yml) checks Julia environments and GitHub
  Actions weekly. Review numerical results when updating dependencies.

## Before the first registration

1. Review the code, tests, documentation and licenses. General expects
   maintainers to understand all generated code. Read the
   [registry policy](https://github.com/JuliaRegistries/General#is-there-any-policy-regarding-the-use-of-llms-in-registered-packages).
2. Publish the repository as `ProtBERT.jl`. Add the real repository URL
   to [CITATION.cff](CITATION.cff). Keep the software citation separate
   from the ProtTrans paper. Add a software DOI only if one is issued.
3. For the release, set the same version in [Project.toml](Project.toml)
   and `CITATION.cff`, for example `0.1.0`. Remove the `-DEV` suffix and
   date the [changelog](CHANGELOG.md). Check the hosted jobs and run the
   pretrained workflow on the release commit.
4. Review the [AutoMerge guidelines](https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/)
   and submit the reviewed commit with [Registrator](https://github.com/JuliaRegistries/Registrator.jl).
