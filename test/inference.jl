using Random: Xoshiro
import LuxCore

@testset "Public inference on a small training layer" begin
    # Keep the pretrained registry closed. This deliberately tiny layer only
    # exercises the public output paths, cache and parameter snapshot logic.
    model = ProtBERT.BertEncoder(hidden_size = 8, num_hidden_layers = 2, num_attention_heads = 2)
    ps, st = LuxCore.setup(Xoshiro(97), model)
    files = (; identity = (; checkpoint = :initialized), vocab = ProtBERT.VOCAB)
    enc = ProtBERT.Pretrained(model, ps, st, files, :cpu, :float32)
    batch = ProtBERT.tokenize(["LQ", "AGT"]; masked_positions = [[2], [1]])
    cache = ProtBERT.OutputCache(8192)
    whole = ProtBERT.encode(enc, batch; attention_layers = (2,), logits = true)
    @test ProtBERT.masked_logits(enc, batch; cache) == whole.logits
    @test ProtBERT.embeddings(enc, batch) == whole.last_hidden_state
    hidden = ProtBERT.embeddings(enc, batch; residues_only = true)
    cropped = ProtBERT.attentions(enc, batch; layer = 2, residues_only = true, cache)
    @test isempty(whole.hidden_states)
    @test collect(keys(whole.attentions)) == [2]
    predictions = ProtBERT.predict_masked(enc, batch; cache)
    @test getproperty.(predictions, :batch) == [1, 2]
    @test getproperty.(predictions, :residue) == [2, 1]
    for (j, n) in enumerate(batch.lengths)
        @test hidden[j] == whole.last_hidden_state[:, 2:(n - 1), j]
        @test cropped[j] == whole.attentions[2][:, 2:(n - 1), 2:(n - 1), j]
        @test all(<(1.0f0), sum(cropped[j]; dims = 3))
        p = predictions[j]
        @test sum(p.probabilities) ≈ 1
        @test p.token == files.vocab[argmax(p.probabilities)]
    end
    @test_throws ArgumentError ProtBERT.predict_masked(enc, "LQ"; masked_positions = Int[])
    @test ProtBERT.encode(enc, "MA").last_hidden_state == ProtBERT.embeddings(enc, "ma")
    @test size(ProtBERT.masked_logits(enc, "L")) == (30, 3, 1)
    @test ProtBERT.predict_masked(enc, "Q"; masked_positions = [1])[1].residue == 1
    @test ProtBERT.numerical_profile(enc).device == "cpu"

    @test_throws ArgumentError ProtBERT.OutputCache(-1)
    @test empty!(cache) === cache
    @test isempty(cache.entries) && iszero(cache.bytes)
    cap = sizeof(whole.logits)
    limited = ProtBERT.OutputCache(cap + sizeof(whole.last_hidden_state))
    before = ProtBERT.masked_logits(enc, batch; cache = limited)
    @test before === ProtBERT.masked_logits(enc, batch; cache = limited)
    altered = deepcopy(batch)
    altered.attention_mask[2, 1] = false
    @test ProtBERT.masked_logits(enc, altered; cache = limited) != before
    @test length(limited.entries) == 1 && limited.bytes <= limited.limit
    @test before !== ProtBERT.masked_logits(enc, batch; cache = limited)
    small = ProtBERT.OutputCache(1)
    @test ProtBERT.masked_logits(enc, batch; cache = small) == before
    @test isempty(small.entries)

    updated = deepcopy(ps)
    updated.mlm.bias[2] += 1
    snapshot = ProtBERT.with_parameters(enc, updated)
    @test snapshot.files.identity.source == files.identity
    @test snapshot.files.identity.checkpoint == :fine_tuned
    @test snapshot.files.identity == ProtBERT.with_parameters(enc, updated).files.identity
    @test ProtBERT.masked_logits(snapshot, batch; cache) != before
    updated.mlm.bias[2] = NaN32
    @test isfinite(snapshot.parameters.mlm.bias[2])
    @test_throws ArgumentError ProtBERT.with_parameters(enc, updated)
    @test_throws ArgumentError ProtBERT.with_parameters(enc, (;))
    resize!(updated.mlm.bias, 1)
    @test_throws DimensionMismatch ProtBERT.with_parameters(enc, updated)
end

@testset "Checkpoint conversion and tied decoder validation" begin
    # Deterministic values and small, non-square axes expose table transposition.
    config = (; hidden_size = 4, vocab_size = 30, type_vocab_size = 2, max_position_embeddings = 9,
        num_hidden_layers = 1, intermediate_size = 16)
    state = Dict{String, Array{Float32}}()
    function record(key, _destination, shape; transpose_table = false)
        state[key] = reshape(Float32.(1:prod(shape)), shape)
    end
    ProtBERT._parameter_tree(record, config)
    word = state["bert.embeddings.word_embeddings.weight"]
    state["cls.predictions.decoder.weight"] = word
    state["cls.predictions.decoder.bias"] = state["cls.predictions.bias"]
    state["bert.pooler.dense.weight"] = zeros(Float32, 4, 4)
    state["bert.pooler.dense.bias"] = zeros(Float32, 4)
    state["cls.seq_relationship.weight"] = zeros(Float32, 2, 4)
    state["cls.seq_relationship.bias"] = zeros(Float32, 2)
    inventory = IOBuffer()
    ps = ProtBERT._convert_weights(copy(state), config, inventory)
    @test ps.embedding.word == transpose(word)
    @test ps.layers[1].up.weight == state["bert.encoder.layer.0.intermediate.dense.weight"]
    @test !hasproperty(ps.mlm, :decoder)
    lines = split(chomp(String(take!(inventory))), '\n')
    @test length(lines) == length(state) + 1
    @test count(contains("tied reference"), lines) == 2
    @test count(contains("outside encoder"), lines) == 4
    invalid(key, val) = ProtBERT._convert_weights(merge(state, Dict(key=>val)), config, nothing)
    @test_throws ArgumentError invalid("cls.predictions.decoder.weight", -word)
    @test_throws ArgumentError invalid("unknown_tensor", word)
    @test_throws ArgumentError invalid("cls.predictions.decoder.bias", zeros(Float64, 30))
    @test_throws DimensionMismatch invalid("cls.predictions.decoder.weight", copy(transpose(word)))
    @test_throws ArgumentError ProtBERT._convert_weights(delete!(state, "cls.predictions.bias"), config, nothing)
end

@testset "Device selection and optional backends" begin
    @test ProtBERT.resolve_device(:cpu) === :cpu
    @test ProtBERT.device_transfer(:cpu) isa ProtBERT.MLDataDevices.CPUDevice
    @test_throws ArgumentError ProtBERT.resolve_device(1)
    @test ProtBERT.on_device(() -> 7, :cpu) == 7
    @test_throws ArgumentError ProtBERT.load_pretrained(; gpu_math = :unknown, local_files_only = true)
    @test_throws ArgumentError ProtBERT.load_pretrained(; gpu_math = :pytorch, local_files_only = true)
    if isnothing(Base.get_extension(ProtBERT, :ProtBERTCUDAExt))
        withenv("MLDATADEVICES_SILENCE_WARN_NO_GPU" => "1") do
            @test ProtBERT.resolve_device(:auto) === :cpu
            @test_throws ArgumentError ProtBERT.resolve_device(:gpu)
        end
    end
end
