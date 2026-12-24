## Third-party notices

Diego Javier Zea and contributors license the new Julia code and documentation
under MIT. See `LICENSE`. The package contains no pretrained weights or
third-party library binaries.

**Models and metadata.** Rostlab publishes
[ProtBert-BFD](https://huggingface.co/Rostlab/prot_bert_bfd/tree/6c5c8a55a52ff08a664dfd584aa1773f125a0487)
and [ProtBert](https://huggingface.co/Rostlab/prot_bert/tree/7a894481acdc12202f0a415dd567f6cfdb698908).
[ProtTrans](https://github.com/agemagician/ProtTrans/blob/27c02f07e65feff8a3e7875f52b8b51225eb3c1c/README.md#license)
identifies the Academic Free License 3.0 for its pretrained models.
Saving the weights in JLD2 changes only their representation. Retain the
model attribution and terms. See `LICENSES/AFL-3.0.txt` and cite
[Elnaggar et al. (2022)](https://doi.org/10.1109/TPAMI.2021.3095381).
The four unmodified files in `test/fixtures/metadata` come from ProtBert-BFD.
Both checkpoints use identical configuration and tokenizer files.
`data/checkpoints.toml` records the revisions and checksums.
The [ProtTrans source](https://github.com/agemagician/ProtTrans/blob/27c02f07e65feff8a3e7875f52b8b51225eb3c1c/LICENSE)
is MIT licensed, copyright 2025 Ahmed Elnaggar. See `LICENSES/ProtTrans-MIT.txt`.

**Reference implementations.** The Julia encoder and tokenizer follow
[Transformers 4.44.2](https://github.com/huggingface/transformers/tree/174890280b340b89c5bfa092f6b4fb0e2dc2d7fc/src/transformers/models/bert)
(Apache 2.0). The Julia CPU and CUDA kernels adapt the operation order of
[PyTorch 2.4.1](https://github.com/pytorch/pytorch/tree/38b96d3399a695e704ed39b60dac733c3fbf20e2)
for matrix products, normalization, activations, reductions and gradients.
See `LICENSES/Transformers-Apache-2.0.txt` and `LICENSES/PyTorch-BSD.txt`.
The tests include selected outputs and digests from these implementations.

**Libraries installed by Julia.** Each library has its own terms. Check the
license supplied with the version you install before redistributing binaries.

- Where available, CPU inference uses oneDNN (Apache 2.0) for GELU and
  SLEEF (Boost Software License 1.0) for softmax.
- Optional Intel oneMKL is proprietary. The tested
  [MKL_jll 2022.2.0+0](https://github.com/JuliaBinaryWrappers/MKL_jll.jl/releases/tag/MKL-v2022.2.0%2B0)
  ships the Intel Simplified Software License of August 2021.
- Optional NVIDIA acceleration uses CUDA.jl and the selected toolkit under
  the [NVIDIA CUDA Toolkit agreement](https://docs.nvidia.com/cuda/eula/index.html).
  The reference tests used [CUDA 12.1](https://github.com/JuliaBinaryWrappers/CUDA_Compiler_jll.jl/releases/tag/CUDA_Compiler-v0.6.8%2B0).

`LICENSES/attribution.toml` records the source revisions, file hashes and
locations of the license texts in the tested Julia artifacts. The manual
also reproduces the notices for the documentation tools used to build it.
