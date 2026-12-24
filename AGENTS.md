# Working on ProtBERT.jl

- Keep training and inference on the same Lux layers. Keep Python out of
  the package and its tests. Put CUDA and MKL methods in `ext/`.
- The decoder shares the word embedding matrix. Attention axes are
  `(head, query, key, batch)`. Crop special tokens after softmax.
- For code changes, run `julia --project=. -e 'using Pkg; Pkg.test()'`.
  For numerical changes, also run the relevant [pretrained checks](CONTRIBUTING.md#check-the-original-models).
  Compare against the independent fixtures in `test/fixtures/pretrained/`.
  Report the hardware tested and distinguish bitwise matches from tolerance checks.
- Edit `README.md` and `CONTRIBUTING.md` for the manual's overview and
  developer guide. [Building the manual](CONTRIBUTING.md#build-the-manual)
  regenerates `docs/src/index.md` and `docs/src/developer.md`.
