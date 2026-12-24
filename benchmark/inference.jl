using ProtBERT, BenchmarkTools, LinearAlgebra, Printf
const backend = Symbol(get(ARGS, 1, "cpu"))
const checkpoint = Symbol(get(ARGS, 2, "prot_bert_bfd"))
if backend === :gpu
    using CUDA
    CUDA.allowscalar(false)
end
sync() = backend === :gpu ? CUDA.synchronize() : nothing
one_run(enc, batch) = (ProtBERT.attentions(enc, batch; residues_only = true); sync())
BLAS.set_num_threads(4)
enc = @time ProtBERT.load_pretrained(checkpoint; device = backend)
for n in (16, 64, 256)
    batch = ProtBERT.tokenize(first(repeat("MHTWALRCKQ", cld(n, 10)), n))
    first_call = @elapsed one_run(enc, batch)
    trial = @benchmark one_run($enc, $batch) samples=5 evals=1 seconds=60
    median_run = median(trial)
    @printf("%s %s L=%d first=%.6fs warm_median=%.6fs residues/s=%.2f julia_alloc_bytes=%d\n",
        checkpoint, backend, n, first_call, median_run.time*1e-9, n/(median_run.time*1e-9),
        median_run.memory)
    flush(stdout)
end
