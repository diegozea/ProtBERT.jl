using Test, ProtBERT
using Statistics: mean

@testset "Rostlab token contract" begin
    batch = ProtBERT.tokenize(["uZ oB", "mA", ""]; masked_positions = [[], [1], []])
    @test batch.input_ids == [2 2 2; 25 4 3; 25 6 0; 25 3 0; 25 0 0; 3 0 0]
    @test batch.lengths == [6, 4, 2]
    @test batch.attention_mask == (batch.input_ids .!= 0)
    @test all(iszero, batch.token_type_ids)
    @test all(==(Int32.(0:5)), eachcol(batch.position_ids))
    @test batch.residue_map[:, 2] == [0, 1, 2, 0, 0, 0]
    for seq in ("AC-G", "M?", "[MASK]", "K", "1")
        @test_throws ArgumentError ProtBERT.tokenize(seq)
    end
    @test_throws ArgumentError ProtBERT.tokenize("A"; masked_positions = [2])
    @test_throws ArgumentError ProtBERT.tokenize("A"; masked_positions = [true])
    @test_throws ArgumentError ProtBERT.tokenize("AB"; masked_positions = [2, 2])
    @test ProtBERT.tokenize("AC"; masked_positions = Iterators.Stateful([1, 2])).input_ids[:, 1] ==
          [2, 4, 4, 3]
    @test_throws ArgumentError ProtBERT.tokenize("AC"; masked_positions = Iterators.Stateful([
        2, 2]))
    letters = "LAGVESIKRDTPNQFYMHCWXUZOB"
    @test vec(ProtBERT.tokenize(letters).input_ids) == [2; 5:25; fill(25, 4); 3]
    @test only(ProtBERT.tokenize(repeat("A", 39998)).lengths) == 40000
    @test_throws ArgumentError ProtBERT.tokenize(repeat("A", 39999))
    @test_throws ArgumentError ProtBERT.tokenize(String[])
end

@testset "Custom token batches and cache shape checks" begin
    b = ProtBERT.tokenize(["AC", "W"])
    b.token_type_ids[2, 1] = 1
    b.position_ids[2, 1] = 39999
    b.attention_mask[2, 1] = false
    input = ProtBERT.inference_input(b)
    @test input.positions[2, 1] == 40000
    @test input.segments[2, 1] == 2
    @test !input.mask[2, 1] && b.lengths == [4, 3]

    # Identical linear bytes once gave a cache hit despite different axes.
    malformed = TokenBatch(b.input_ids, b.attention_mask, reshape(b.position_ids, 2, 4),
        b.token_type_ids, b.residue_map, b.lengths)
    @test_throws DimensionMismatch ProtBERT.inference_input(malformed)
    @test_throws DimensionMismatch ProtBERT.cache_key(nothing, malformed, (), (), false)
    for (field, invalid) in ((:input_ids, -1), (:input_ids, 30), (:position_ids, -1),
        (:position_ids, 40000), (:token_type_ids, 2),
        (:residue_map, -1), (:lengths, 1), (:lengths, 5))
        bad = deepcopy(b)
        getproperty(bad, field)[1] = invalid
        @test_throws ArgumentError ProtBERT.inference_input(bad)
    end
    b.attention_mask[:, 2] .= false
    @test_throws ArgumentError ProtBERT.inference_input(b)
    pop!(b.lengths)
    @test_throws DimensionMismatch ProtBERT.inference_input(b)
end

@testset "Exact reductions and directional head splitting" begin
    x = Float32[3 0; 1 4; 2 2; 6 8]
    scale = Float32[1, 2, 3, 4]
    bias = Float32[3, 1, 2, 0]
    y = ProtBERT.normalize_features(x, (weight = scale, bias = bias), 1.0f-12)
    @test y[:, 1] ≈ scale .* ((x[:, 1] .- 3) ./ sqrt(3.5f0)) .+ bias
    @test ProtBERT.split_heads(x, 2, 2, 1)[:, :, 1] == x[1:2, :]
    @test ProtBERT.split_heads(x, 2, 2, 1)[:, :, 2] == x[3:4, :]
    input = ProtBERT.inference_input(ProtBERT.tokenize("AC"); hidden_layers = (0, 30), attention_layers = (3,))
    @test vec(input.ids) == [3, 7, 24, 4]
    @test vec(input.positions) == 1:4
    @test_throws ArgumentError ProtBERT.inference_input(ProtBERT.tokenize("A"); attention_layers = (0,))
    @test_throws ArgumentError ProtBERT.inference_input(ProtBERT.tokenize("A"); attention_layers = (true,))
    layers = Iterators.Stateful([0, 2, 30])
    @test ProtBERT.inference_input(ProtBERT.tokenize("AC"); hidden_layers = layers).hidden ==
          (0, 2, 30)
    @test_throws DimensionMismatch ProtBERT.layernorm(zeros(Float32, 1024, 1),
        (weight = scale, bias = bias), 1.0f-12)
end

@testset "CPU score scaling" begin
    # Match the division path bit for bit even for signed zeros and subnormals.
    x = reshape(Float32[0, -0.0, nextfloat(0.0f0), floatmin(Float32), 1.23, -42], 3, 2)
    for mask in (trues(3), Bool[1, 0, 1]), excluded in (-Inf32, -floatmax(Float32))

        expected = ifelse.(mask, x ./ 8.0f0, excluded)
        actual = ProtBERT.scale_scores!(copy(x), mask, 8.0f0, excluded)
        @test reinterpret(UInt32, actual) == reinterpret(UInt32, expected)
    end
end

@testset "Per-call CPU buffers and retained layers" begin
    # Distinct fixed values exercise each projection and both head axes.
    block(n, m, offset) = (weight = reshape(sin.(Float32.(1:(n * m)) .+ offset), n, m),
        bias = Float32.(1:n) ./ 8)
    norm = (weight = ones(Float32, 4), bias = zeros(Float32, 4))
    p = (query = block(4, 4, 1), key = block(4, 4, 2), value = block(4, 4, 3),
        out = block(4, 4, 4), attnorm = norm, up = block(8, 4, 5), down = block(4, 8, 6), ffnorm = norm)
    x = reshape(cos.(Float32.(1:24)), 4, 6)
    original = copy(x)
    mask = reshape(Bool[1, 1, 1, 1, 1, 0], 3, 1, 1, 2)
    workspace = ProtBERT.encoder_workspace(Val(:default), x, p, 2, 3, 2)
    forward(x, backend) = ProtBERT.encoder_block(x, p, mask, 2, 3, 2, 1.0f-12, backend)
    h1, a1 = forward(x, Val(:default))
    h2, a2 = forward(h1, Val(:default))
    got1, probs1 = forward(x, workspace)
    saved = ProtBERT.retain_hidden(workspace, got1)
    retained = permutedims(probs1, (3, 2, 1, 4))
    got2, probs2 = forward(got1, workspace)
    @test original == x
    @test saved == h1 && got2 == h2
    @test saved !== got1 && got1 === got2
    @test retained == permutedims(a1, (3, 2, 1, 4))
    @test probs2 == a2
    @test all(iszero, probs2[3, :, :, 2])
    @test_throws DimensionMismatch ProtBERT.cpu_layernorm!(similar(x, 4, 5), x, norm, 1.0f-12)

    # Exercise the entire Lux call with two compact blocks and a padded batch.
    # Comparing both hidden states catches keeping an alias to mutable scratch.
    table(n, shift) = reshape(cos.(Float32.(1:(4 * n)) .+ shift), 4, n)
    e = (word = table(30, 2), segment = table(2, 3), position = table(3, 5), norm = norm)
    b = ProtBERT.tokenize(["A", ""])
    b.token_type_ids[2, 1] = 1
    b.position_ids[1, 2] = 2
    input = ProtBERT.inference_input(b; hidden_layers = (0, 1, 2), attention_layers = (1, 2))
    expected = e.word[:, input.ids] .+ e.segment[:, input.segments] .+
               e.position[:, input.positions]
    @test ProtBERT.embedding_sum(e.word, e.segment, e.position, input) == reshape(expected, 4, 6)
    emb = ProtBERT.layernorm(reshape(expected, 4, 6), norm, 1.0f-12)
    h1, a1 = forward(emb, Val(:default))
    h2, a2 = forward(h1, Val(:default))
    m = ProtBERT.BertEncoder(nothing, 2, 1.0f-12)
    mlm = (transform = block(4, 4, 7), norm = norm, bias = zeros(Float32, 30))
    params = (embedding = e, layers = (p, p), mlm = mlm)
    result, _ = @inferred m(input, params, (;))
    @test result.hidden_states[0] == reshape(emb, 4, 3, 2)
    @test result.hidden_states[1] == reshape(h1, 4, 3, 2)
    @test result.hidden_states[2] == result.last_hidden_state == reshape(h2, 4, 3, 2)
    @test result.attentions[1] == permutedims(a1, (3, 2, 1, 4))
    @test result.attentions[2] == permutedims(a2, (3, 2, 1, 4))
    # Layout changes storage order only, including rectangular feed-forward weights.
    packed = @inferred ProtBERT.row_major_projections(params)
    @test packed == params
    @test packed.embedding === params.embedding
    @test ProtBERT.projection_layout(params) === :column_major
    @test ProtBERT.projection_layout(packed) === :row_major
    @test stride(packed.layers[1].up.weight, 2) == 1
    @test packed.mlm.bias === params.mlm.bias
    # The same bounded cache can hold all three CPU output requests.
    enc = ProtBERT.Pretrained(m, params, (;), (identity = (; checkpoint = :tiny),), :cpu, :float32)
    @test repr(enc) == repr("text/plain", enc) ==
          "ProtBERT encoder tiny (2 layers, 2 heads, cpu, float32)"
    cache = ProtBERT.OutputCache(8192)
    for _ in 1:2
        @test ProtBERT.attentions(enc, b; layer = 2, cache) == result.attentions[2]
        @test ProtBERT.encode(enc, b; cache).logits === nothing
        @test size(ProtBERT.masked_logits(enc, b; cache)) == (30, 3, 2)
    end
    @test length(cache.entries) == 3
    hit = ProtBERT.attentions(enc, b; layer = 2, cache)
    @test hit === ProtBERT.attentions(enc, b; layer = 2, cache)

    if ProtBERT.oneDNN_jll.is_available()
        handle = ProtBERT.oneDNN_jll.libdnnl_handle
        query = ProtBERT.Libdl.dlsym_e(handle, :omp_get_max_threads)
        if query != C_NULL
            threads = ccall(query, Cint, ())
            y = ProtBERT.dnnl_gelu(x)
            @test ccall(query, Cint, ()) == threads
            @test y == ProtBERT.dnnl_gelu!(copy(x), x)
            up = reshape(sin.(Float32.(1:(4096 * 38))), 4096, :)
            single = ProtBERT.dnnl_gelu(up)
            @test reinterpret(UInt32, ProtBERT.dnnl_gelu!(up, up, 4)) == reinterpret(UInt32, single)
            @test ccall(query, Cint, ()) == threads
        end
    end
end

@testset "Native parameter inventory paths" begin
    tree = (layers = ((weight = Float32[1],), (weight = Float32[2],)),)
    @test ProtBERT._native_paths!(Set{String}(), tree, "") ==
          Set(["layers.1.weight", "layers.2.weight"])
    @test_throws ArgumentError ProtBERT._native_paths!(Set{String}(), (invalid = :scalar,), "")
    @test_throws ArgumentError ProtBERT._native_paths!(Set{String}(), (wrong_type = Float64[1],), "")
end

@testset "Offline checkpoint identities" begin
    bfd = ProtBERT.checkpoint_identity(:prot_bert_bfd)
    plain = ProtBERT.checkpoint_identity(:prot_bert)
    @test bfd.vocab_sha256 == plain.vocab_sha256
    @test_throws ArgumentError ProtBERT.load_pretrained(; projection_layout = :invalid, local_files_only = true)
    @test_throws "requires a native CUDA GPU" ProtBERT.load_pretrained(;
        projection_layout = :row_major, device = :cpu, local_files_only = true)
    registry = ProtBERT.TOML.parsefile(pkgdir(ProtBERT, "data", "checkpoints.toml"))
    @test Set(keys(registry)) == Set(("prot_bert_bfd", "prot_bert"))
    for name in keys(registry)
        # Each inventory has a header and one row per original PyTorch tensor.
        @test countlines(ProtBERT._data_path("$name.tsv")) == 1 + 496
    end
    @test bfd.weights_sha256 == "89a5b439bde4df5e6b09a7e568066a66eabacb69cbca6cbae59e98f9756db804"
    @test plain.weights_sha256 == "6ea3edd26cfefc3111176100ee2a027ed510f9c86b63e5b53a2a050b59f2af9d"
    @test_throws ArgumentError ProtBERT.load_pretrained(:fine_tuned; local_files_only = true)
    updated = (; identity = (; checkpoint = :fine_tuned))
    @test_throws "only original weights" ProtBERT._check_native(nothing, updated)
    @test_throws ArgumentError ProtBERT.checkpoint_identity(:bert)
end

@testset "Pinned Hub snapshots and local input" begin
    fixture = joinpath(@__DIR__, "fixtures", "metadata")
    for name in (:prot_bert_bfd, :prot_bert)
        id = ProtBERT.checkpoint_identity(name)
        mktempdir() do cache_dir
            snapshots = mkpath(joinpath(cache_dir, "models--Rostlab--$name", "snapshots"))
            cp(fixture, joinpath(snapshots, "main"))
            withenv("PROTBERT_CACHE" => nothing, "HF_HUB_CACHE" => cache_dir, "HF_HUB_OFFLINE" => "1") do
                @test_throws "local_files_only" ProtBERT.checkpoint_files(name; weights = false)
                model_dir = joinpath(snapshots, id.revision)
                cp(fixture, model_dir)
                files = ProtBERT.checkpoint_files(name; weights = false)
                @test files.directory == model_dir
                @test files.identity == id
                @test files.config.hidden_size == 1024
                @test files.config["num_attention_heads"] == 16
                @test files.config.architectures == ["BertForMaskedLM"]
                @test files.tokenizer_config.do_lower_case === false
                @test files.tokenizer_config.special_tokens_map_file === nothing
                @test files.special_tokens.mask_token == "[MASK]"
                @test files.vocab ==
                      ProtBERT.checkpoint_files(name; model_dir = fixture, weights = false).vocab
                @test_throws ArgumentError ProtBERT.checkpoint_files(name; cache_dir, model_dir)
                @test_throws "Missing local checkpoint file" ProtBERT.checkpoint_files(name; model_dir)
                @test_throws "local_files_only" ProtBERT.checkpoint_files(name; cache_dir, local_files_only = true)
                weights = joinpath(model_dir, "pytorch_model.bin")
                write(weights, "corrupt")
                @test_throws "SHA-256 mismatch" ProtBERT.checkpoint_files(name; cache_dir)
                @test_throws "SHA-256 mismatch" ProtBERT.load_pretrained(name; model_dir)
                @test read(weights, String) == "corrupt"
                write(joinpath(model_dir, "config.json"), "{}")
                @test_throws "SHA-256 mismatch" ProtBERT.checkpoint_files(name; weights = false)
            end
        end
    end
end

@testset "Protect checkpoint assets" begin
    mktempdir() do directory
        files = (; directory)
        for name in ("config.json", "vocab.txt", "tokenizer_config.json",
            "special_tokens_map.json", "pytorch_model.bin")
            source = joinpath(directory, name)
            write(source, "original")
            @test_throws ArgumentError ProtBERT.load_parameters(files; inventory = source)
            @test_throws ArgumentError ProtBERT.save_parameters(source, files, nothing)
            @test read(source, String) == "original"
        end
        if Sys.isunix()
            alias = joinpath(directory, "inventory.tsv")
            symlink(joinpath(directory, "vocab.txt"), alias)
            @test_throws ArgumentError ProtBERT.load_parameters(files; inventory = alias)
        end
        native_file = joinpath(directory, "native.jld2")
        @test isnothing(ProtBERT._check_output_path(native_file, files))
        @test_throws "inventory requires" ProtBERT.load_pretrained(;
            cache_dir = directory, local_files_only = true, native_file, inventory = "result.tsv")
    end
end

@testset "Verified checkpoint stream" begin
    mktempdir() do directory
        path = joinpath(directory, "pytorch_model.bin")
        for n in (0, 7, 1 << 20, (1 << 20) + 13)
            bytes = [UInt8(mod(i, 251)) for i in 1:n]
            write(path, bytes)
            @test ProtBERT._file_sha256(path) == bytes2hex(ProtBERT.SHA.sha256(bytes))
        end
        identity = (; weights_sha256 = ProtBERT._file_sha256(path))
        open(path, "r+") do io
            seekend(io)
            write(io, UInt8(0xff))
        end
        # A retained descriptor's metadata must never authorize parsing changed bytes.
        @test_throws ArgumentError ProtBERT.load_parameters((; directory, identity))
    end
end

@testset "Native Lux device contract" begin
    dev = ProtBERT.MLDataDevices.cpu_device()
    @test ProtBERT.resolve_device(dev) === :cpu
    @test_throws ArgumentError ProtBERT.resolve_device(ProtBERT.MLDataDevices.cpu_device(Float16))
    @test_throws ArgumentError ProtBERT.resolve_device(:not_a_device)
    x = ProtBERT.inference_input(ProtBERT.tokenize("L"); device = dev)
    @test x.ids isa Matrix{Int32} && x.ids[:, 1] == Int32[3, 6, 4]
    @test eltype(x.mask) === Bool
end

@testset "Contiguous CPU attention head reorder" begin
    for dims in ((2, 3, 5, 2), (64, 16, 3, 1), (64, 17, 16, 3))
        x = reshape(Float32.(1:prod(dims)), dims)
        expected = permutedims(x, (1, 3, 2, 4))
        dest = similar(expected)
        @test (@inferred ProtBERT.reorder_heads!(dest, x)) === dest
        @test dest == expected
        @test ProtBERT.reorder_heads!(similar(x), dest) == x
        @test_throws DimensionMismatch ProtBERT.reorder_heads!(similar(x), x)
        @test_throws ArgumentError ProtBERT.reorder_heads!(reshape(x, size(dest)), x)
    end
end

@testset "Native tensor inventory digests" begin
    # Signed zeros and infinities retain their exact IEEE representations.
    for a in (Float32[], Float32[-0.0, 0.0, Inf, -Inf], ones(Float32, 513, 512))
        expected = reinterpret(UInt8, htol.(reinterpret(UInt32, vec(a))))
        @test ProtBERT._tensor_digest(a) == bytes2hex(ProtBERT.SHA.sha256(expected))
    end
end

@testset "CPU backend selection is local to the encoder" begin
    P = ProtBERT
    initial = P.blas_identity()
    threads = P.LinearAlgebra.BLAS.get_num_threads()
    @test P.blas_threads(Val(:default)) == threads
    @test P.blas_threads(Val(:torch_mkl)) == 4
    @test P.cpu_profile(:default, :cpu) === Val(:default)
    @test P.cpu_profile(:default, :gpu) === Val(:default)
    @test P.cpu_profile(nothing, :gpu) === Val(:default)
    @test_throws ArgumentError P.BertEncoder(; cpu_math = nothing)
    @test_throws ArgumentError P.cpu_profile(:auto, :gpu)
    @test_throws ArgumentError P.cpu_profile(:unknown, :cpu)
    @test_throws ArgumentError P.cpu_profile(:torch_mkl, :gpu)
    if isnothing(Base.get_extension(P, :ProtBERTMKLExt))
        @test P.cpu_profile(nothing, :cpu) === Val(:default)
        @test_throws ArgumentError P.load_pretrained(; cpu_math = :auto, local_files_only = true)
        @test_throws ArgumentError P.load_pretrained(; cpu_math = :torch_mkl, local_files_only = true)
    end
    @test P.blas_identity() == initial
    @test P.LinearAlgebra.BLAS.get_num_threads() == threads
    refs = P.TOML.parsefile(pkgdir(P, "data", "cpu_reference.toml"))
    for name in (:prot_bert_bfd, :prot_bert)
        ref = refs[string(name)]
        @test ref["revision"] == P.checkpoint_identity(name).revision
        @test Set(keys(ref["probes"])) == Set(("1ubq", "1vii", "tokens17"))
        for case in values(ref["probes"])
            @test P.tokenize(case["sequences"]) isa P.TokenBatch
            for key in ("hidden_0", "hidden_1", "hidden_30", "attention_1", "attention_30", "logits")
                @test occursin(r"^[0-9a-f]{64}$", case[key])
            end
        end
    end
end

@testset "GELU and stable CPU softmax" begin
    x = reshape(Float32[-8, -3, -1, 0, 0.5, 1, 3, 8], 4, 2)
    # GELU(x) = x times the standard normal cumulative probability at x.
    expected = x .* ProtBERT.SpecialFunctions.erfc.(-Float64.(x) ./ sqrt(2)) ./ 2
    # GELU multiplies a probability by x. Scale its rounding error by the
    # input, since the negative tail can be tiny even for a large input.
    # oneDNN's vector approximation has a larger error than scalar erf.
    unit = eps(Float32) .* abs.(x)
    @test all(abs.(ProtBERT.activate(x) .- expected) .<= 4 .* unit)
    @test all(abs.(ProtBERT.activate(Val(:pytorch), x) .- expected) .<= 2 .* unit)

    # A naive exponentiation overflows in one column and underflows in the other.
    for n in (1, 15, 16, 17, 30, 65)
        scores = Float32.(1:n) .+ Float32[1000 -1000]
        probs = ProtBERT.softmax_columns!(copy(scores))
        expected = exp.(Float64.(1:n) .- n)
        expected ./= sum(expected)
        @test all(isapprox.(probs, expected; atol = 1e-8, rtol = 2e-6))
    end
end

@testset "CPU LayerNorm chunks and softmax boundaries" begin
    # Each lane receives 16 copies per chunk, so both population moments
    # can be derived exactly without another floating-point reduction.
    ramp = repeat(Float32.(1:8); inner = 128)
    x = hcat(ramp, reverse(ramp), fill(7.0f0, 1024))
    for j in 1:3
        means, moments = @inferred ProtBERT.column_moments(x, j)
        @test all(==(j == 3 ? 7.0f0 : 4.5f0), means)
        @test all(==(j == 3 ? 0.0f0 : 672.0f0), moments)
    end
    norm = (weight = ones(Float32, 1024), bias = zeros(Float32, 1024))
    y = @inferred ProtBERT.cpu_layernorm(x, norm, 1.0f-12)
    @test y[:, 1] == (ramp .- 4.5f0) .* inv(sqrt(5.25f0))
    @test y[:, 2] == reverse(y[:, 1])
    @test all(iszero, y[:, 3])

    @test_throws DimensionMismatch ProtBERT.softmax_gradient!(zeros(Float32, 16, 1), zeros(Float32, 16, 2))
    # Sweep the location of a unique maximum, including partial vectors.
    for n in (1:65..., 78, 127, 128, 129, 511)
        # Cancellation exposes both the order of the final fold and the
        # placement of a ragged tail. Compute it independently with loops.
        data = repeat(Float32[1e8, -1e8, 1, 2, 0.1, -3, 0.015], cld(n, 7))[1:n]
        lanes = zeros(Float32, n < 16 ? 1 : 16)
        for i in eachindex(data)
            lanes[mod1(i, length(lanes))] += data[i]
        end
        while length(lanes) > 1
            half = length(lanes) ÷ 2
            lanes = lanes[1:half] + lanes[(half + 1):end]
        end
        @test (@inferred ProtBERT.column_sum(data)) === only(lanes)
        scores = fill(-floatmax(Float32), n)
        @test all(eachindex(scores)) do i
            scores[i] = -1.0f0
            peak = ProtBERT.column_max(scores)
            scores[i] = -floatmax(Float32)
            peak === -1.0f0
        end
    end
end

include("inference.jl")
include("training.jl")
include("accelerator.jl")
include("quality.jl")
