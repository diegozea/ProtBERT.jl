using BenchmarkTools: BenchmarkGroup, @benchmarkable
using Random: Xoshiro
import LuxCore, ProtBERT

# AirspeedVelocity runs the same script on both revisions. A single block
# keeps the original matrix sizes and needs no pretrained model download.
const SUITE = BenchmarkGroup()
let model = ProtBERT.BertEncoder(; num_hidden_layers = 1)
    ps, st = LuxCore.setup(Xoshiro(42), model)
    for n in (32, 128)
        sequence = first(repeat("LQSCEMRGNYPATIDWFHVK", cld(n, 20)), n)
        batch = ProtBERT.tokenize(sequence; masked_positions = [2])
        input = ProtBERT.inference_input(batch; attention_layers = (1,), logits = true)
        SUITE["tokenize-$n"] = @benchmarkable ProtBERT.tokenize($sequence; masked_positions = [2])
        SUITE["one-layer-$n"] = @benchmarkable $model($input, $ps, $st) evals=1
    end
end
