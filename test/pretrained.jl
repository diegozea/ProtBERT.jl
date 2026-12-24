# Opt-in integration test. See CONTRIBUTING.md for the device profiles.
using ProtBERT, SHA, TOML, Test
include("manual.jl")
include_doctest("inference", "inspect_batch")

const FIXTURES = joinpath(@__DIR__, "fixtures", "pretrained")
const PROFILE = only(ARGS)
PROFILE in ("cpu", "mkl", "gpu", "gpu-reference") || error("unknown profile $PROFILE")
const GPU_REFERENCE = PROFILE == "gpu-reference"
const GPU = GPU_REFERENCE || PROFILE == "gpu"
if GPU
    using CUDA
    CUDA.functional(true) || error("a functional NVIDIA GPU is required")
    CUDA.allowscalar(false)
    CUDA.math_mode!(CUDA.PEDANTIC_MATH)
    CUDA.versioninfo()
    if GPU_REFERENCE
        @test CUDA.runtime_version() == v"12.1"
        @test CUDA.compiler_version() == v"12.1.105"
    end
elseif PROFILE == "mkl"
    using MKL_jll
end

if GPU
    @testset "CUDA handle cleanup" begin
        ext = Base.get_extension(ProtBERT, :ProtBERTCUDAExt)
        if ext.HAS_CUBLASLT && ext.cuBLAS.version() >= v"12"
            # Use a separate handle. Finalizer errors at exit alone don't fail tests.
            handle = ext.matmul_handle(CUDA.context())
            @test handle[] != C_NULL
            finalize(handle)
            @test handle[] == C_NULL
        end
    end

    @testset "CUDA channel sums" begin
        # A pack can hold four values even when the input has fewer channels.
        # Small integers keep the expected sum exact for either reduction order.
        for shape in ((4, 1), (4, 2), (4, 3, 2), (129, 7), (17, 8, 3))
            x = reshape(Float32.(mod.(1:prod(shape), 17) .- 8), shape)
            expected = vec(sum(x; dims = (1, 3)))
            device_x = CUDA.CuArray(x)
            for inner in (false, true)
                result = @inferred ProtBERT.cuda_channel_sum(device_x; inner)
                @test result isa CUDA.CuVector{Float32}
                @test Array(result) == expected
            end
        end
    end
end

function check_values(actual, values, atol, rtol)
    expected = Float32.(values)
    @test eltype(actual) == Float32
    @test length(actual) == length(expected)
    data = vec(Array(actual))
    if GPU_REFERENCE
        @test reinterpret(UInt32, data) == reinterpret(UInt32, expected)
    else
        @test all(abs.(data .- expected) .<= atol .+ rtol .* abs.(expected))
    end
end

function check_archive(enc, batch, logits)
    mktempdir() do directory
        file = joinpath(directory, "model.jld2")
        ProtBERT.save_parameters(file, enc.files, enc.parameters)
        # Reopen the archive in a standalone directory without pytorch_model.bin.
        for name in ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
            cp(joinpath(enc.files.directory, name), joinpath(directory, name); follow_symlinks = true)
        end
        restored = ProtBERT.load_pretrained(enc.files.identity.checkpoint;
            model_dir = directory, native_file = file, local_files_only = true)
        @test restored.files.identity == enc.files.identity
        @test isequal(ProtBERT.masked_logits(restored, batch), logits)
    end
end

function check_manual(enc)
    out, predictions, attention = inspect_batch(enc, ["MKTAY", "HCW"], [[3], Int[]])
    prediction = only(predictions)
    @test size(out.last_hidden_state) == (1024, 7, 2)
    @test size(out.hidden_states[0]) == size(out.hidden_states[15]) == (1024, 7, 2)
    @test size(out.attentions[30]) == (16, 7, 7, 2)
    @test (prediction.batch, prediction.residue, prediction.token) == (1, 3, "K")
    @test size.(attention) == [(16, 5, 5), (16, 3, 3)]
end

function check_single(enc, ref)
    @test enc.files.identity.revision == ref["revision"]
    @test enc.files.identity.weights_sha256 == ref["weights_sha256"]
    batch = ProtBERT.tokenize(ref["sequence"]; masked_positions = ref["mask"])
    @test vec(batch.input_ids) == ref["input_ids"]
    out = ProtBERT.encode(
        enc, batch; hidden_layers = (0, 1), attention_layers = (30,), logits = true)
    if GPU
        @test out.logits isa CUDA.CuArray{Float32}
        @test out.last_hidden_state isa CUDA.CuArray{Float32}
        @test out.attentions[30] isa CUDA.CuArray{Float32}
    end
    rows = ref["features"]
    check_values(Array(out.hidden_states[0])[rows, :, 1], ref["hidden_0"], 2e-6, 1e-6)
    check_values(Array(out.hidden_states[1])[rows, :, 1], ref["hidden_1"], 8e-6, 2e-6)
    check_values(Array(out.last_hidden_state)[rows, :, 1], ref["hidden_30"], 3e-5, 1e-5)
    attention = Array(out.attentions[30])[ref["heads"], :, :, 1]
    check_values(permutedims(attention, (3, 2, 1)), ref["attention_30"], 3e-5, 1e-5)
    check_values(out.logits, ref["logits"], 7e-5, 1e-5)
    prediction = only(ProtBERT.predict_masked(enc, batch))
    @test prediction.residue == only(ref["mask"])
    check_values(prediction.probabilities, ref["mask_probs"], 4e-6, 1e-6)
    PROFILE == "cpu" && check_archive(enc, batch, out.logits)
end

function check_projections(enc, checkpoint, layout, rows)
    records = filter(row -> row[1] == string(checkpoint) && row[2] == layout, rows)
    @test sort(length.(getindex.(records, 3))) == [56, 76]
    for row in records
        seq = row[3]
        out = ProtBERT.encode(
            enc, seq; hidden_layers = (0, 1), attention_layers = (1, 30), logits = true)
        # Match the order of the reference bytes, including query and key direction.
        tensors = (out.hidden_states[0], out.hidden_states[1], out.last_hidden_state,
            permutedims(out.attentions[1], (3, 2, 1, 4)),
            permutedims(out.attentions[30], (3, 2, 1, 4)), out.logits)
        @test length(row) == 3 + length(tensors)
        for (i, tensor) in enumerate(tensors)
            @test tensor isa CUDA.CuArray{Float32}
            @test bytes2hex(sha256(reinterpret(UInt8, vec(Array(tensor))))) == row[i + 3]
        end
        cache = ProtBERT.OutputCache(1 << 20)
        a = ProtBERT.attentions(enc, seq; cache)
        @test a === ProtBERT.attentions(enc, seq; cache)
        @test a == out.attentions[30]
    end
end

@testset "Rostlab checkpoints ($PROFILE)" begin
    ref = TOML.parsefile(joinpath(FIXTURES, GPU ? "single-cuda.toml" : "single.toml"))
    layouts = GPU_REFERENCE ? (:column_major, :row_major) : (:column_major,)
    rows = [split(s, '\t')
            for s in Iterators.drop(eachline(joinpath(FIXTURES, "projections.tsv")), 1)]
    @test length(rows) == 8
    @testset "$name/$layout" for name in (:prot_bert_bfd, :prot_bert), layout in layouts

        enc = ProtBERT.load_pretrained(
            name; device = GPU ? :gpu : :cpu, projection_layout = layout,
            gpu_math = GPU_REFERENCE ? :pytorch : :native)
        if GPU
            info = ProtBERT.numerical_profile(enc)
            @test info.projection_layout == layout
            @test info.gpu_math === (GPU_REFERENCE ? :pytorch : :native)
            @test info.compiler == string(CUDA.compiler_version())
            @test enc.parameters.embedding.word isa CUDA.CuArray{Float32}
        else
            @test ProtBERT.cpu_math(enc) === (PROFILE == "mkl" ? :torch_mkl : :default)
        end
        layout === :column_major && check_single(enc, ref[string(name)])
        name === :prot_bert_bfd && layout === :column_major && check_manual(enc)
        GPU_REFERENCE && check_projections(enc, name, string(layout), rows)
        GC.gc()
    end
end
