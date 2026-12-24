# Run test/pretrained.jl first to populate the official checkpoint cache.
# Exercise an actual Lux update on a private copy of the official weights.
using Test
include("manual.jl")
include_doctest("training", "finetune")

const REFERENCE = only(ARGS) == "gpu-reference"
const DEVICE = REFERENCE ? :gpu : Symbol(only(ARGS))
DEVICE in (:cpu, :gpu) || error("pass cpu or gpu")
if DEVICE === :gpu
    using CUDA
    CUDA.functional(true) || error("a functional GPU is required")
    CUDA.allowscalar(false)
    CUDA.math_mode!(CUDA.PEDANTIC_MATH)
end

@testset "Lux.Training with ProtBert-BFD ($DEVICE)" begin
    encoder = ProtBERT.load_pretrained(:prot_bert_bfd; device = DEVICE, local_files_only = true,
        gpu_math = REFERENCE ? :pytorch : :native)
    batch = ProtBERT.training_batch(["MAUQW", "DLBZOGYFTP"]; masked_positions = [[2], [7, 9]], device = DEVICE)
    original = copy(encoder.parameters.mlm.bias)
    ts, loss = finetune_mlm(encoder, batch)
    @test ts.step == 1
    @test isfinite(loss)
    @test ts.parameters.mlm.bias != original
    @test encoder.parameters.mlm.bias == original
    @test isfinite(ProtBERT.training_loss(ts.model, ts.parameters, ts.states, batch))
    updated = ProtBERT.with_parameters(encoder, ts.parameters)
    tokens = ProtBERT.tokenize("MAUQW"; masked_positions = [2])
    logits = ProtBERT.masked_logits(updated, tokens)
    @test size(logits) == (30, 7, 1)
    @test all(isfinite, logits)
    @test only(ProtBERT.predict_masked(updated, tokens)).residue == 2
    if DEVICE === :gpu
        @test ts.parameters.embedding.word isa CUDA.CuArray
    end
end
