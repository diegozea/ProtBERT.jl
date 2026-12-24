using BenchmarkTools, ProtBERT

# PkgBenchmark entry point. Interpolation retains one verified, loaded model per checkpoint.
const SUITE = BenchmarkGroup()
for name in (:prot_bert_bfd, :prot_bert)
    enc = ProtBERT.load_pretrained(name; device = :cpu, local_files_only = true)
    group = SUITE[string(name)] = BenchmarkGroup()
    for n in (32, 128)
        seq = first(repeat("LQSCEMRGNYPATIDWFHVK", cld(n, 20)), n)
        batch = ProtBERT.tokenize(seq; masked_positions = [2])
        group["attention-$n"] = @benchmarkable ProtBERT.attentions($enc, $batch; residues_only = true) evals=1 samples=5 seconds=120
        group["mlm-$n"] = @benchmarkable ProtBERT.masked_logits($enc, $batch) evals=1 samples=5 seconds=120
    end
end
