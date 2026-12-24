import HuggingFaceApi
import OpenSSL
import TOML
import Pickle
import JLD2
import JSON

# A checkpoint is a saved set of learned numbers. We also need the exact
# vocabulary and configuration that give those numbers meaning.
# A different token order would silently assign the wrong vector to each letter.
const NATIVE_WEIGHT_SCHEMA = "ProtBERT/Lux-Float32/v1"

# Resolve these small reference files relative to the installed package.
# The downloaded weights live separately in the user's cache.
_data_path(name) = pkgdir(@__MODULE__, "data", name)

# Digest the file in bounded memory, using the CPU implementation selected by libcrypto.
function _stream_sha256(io, nbytes = stat(io).size)
    buffer = Vector{UInt8}(undef, clamp(nbytes, 1, 1 << 20))
    context = OpenSSL.EvpDigestContext()
    try
        OpenSSL.digest_init(context, OpenSSL.EvpSHA256())
        while !eof(io)
            n = readbytes!(io, buffer)
            resize!(buffer, n)
            OpenSSL.digest_update(context, buffer)
        end
        return bytes2hex(OpenSSL.digest_final(context))
    finally
        finalize(context)
    end
end
_file_sha256(path) = open(_stream_sha256, path)

function _verify_file(path, digest)
    observed = _file_sha256(path)
    observed == digest ||
        throw(ArgumentError("SHA-256 mismatch at $path: observed $observed, expected $digest"))
    return path
end

# Both Rostlab repositories are public. Keep personal Hub credentials out of
# these requests and leave the client's offline default in effect.
function _hub_snapshot(id, filenames, cache_dir, local_files_only)
    root = @something cache_dir get(ENV, "PROTBERT_CACHE", nothing) HuggingFaceApi.hf_hub_cache()
    offline = local_files_only ? (; local_files_only = true) : (;)
    directories = map(filenames) do name
        url = HuggingFaceApi.HuggingFaceURL(id.repository, name; revision = id.revision)
        path = HuggingFaceApi.cached_download(url; cache_dir = root, auth_token = nothing, offline...)
        dirname(path)
    end
    # All files must come from the same saved revision, even if some were already cached.
    directory = only(unique(directories))
    basename(directory) == id.revision ||
        error("Hub returned a different revision for $(id.repository)")
    return abspath(directory)
end

function _identity(checkpoint, spec)
    hashes = spec["sha256"]
    return (; checkpoint, repository = spec["repository"], revision = spec["revision"],
        weights_sha256 = hashes["pytorch_model.bin"], config_sha256 = hashes["config.json"],
        vocab_sha256 = hashes["vocab.txt"], tokenizer_sha256 = hashes["tokenizer_config.json"],
        special_tokens_sha256 = hashes["special_tokens_map.json"])
end

function _checkpoint_spec(checkpoint)
    return get(TOML.parsefile(_data_path("checkpoints.toml")), String(checkpoint)) do
        throw(ArgumentError("Unknown checkpoint $checkpoint. Choose :prot_bert or :prot_bert_bfd."))
    end
end

"""
    checkpoint_identity(checkpoint::Symbol)

Read the pinned repository, revision and file hashes for `:prot_bert_bfd`
or `:prot_bert` without downloading files.
"""
checkpoint_identity(checkpoint::Symbol) = _identity(checkpoint, _checkpoint_spec(checkpoint))

# load_parameters verifies the large file on the same stream it parses.
# Only the standalone checkpoint_files API needs to hash it here.
function _checkpoint_files(checkpoint, cache_dir, model_dir, local_files_only, weights)
    isnothing(cache_dir) || isnothing(model_dir) ||
        throw(ArgumentError("choose a Hub cache_dir or a local model_dir"))
    spec = _checkpoint_spec(checkpoint)
    identity = _identity(checkpoint, spec)
    hashes = spec["sha256"]
    names = sort!(collect(keys(hashes)))
    weights || filter!(!=("pytorch_model.bin"), names)
    directory = isnothing(model_dir) ?
                _hub_snapshot(identity, names, cache_dir, local_files_only) : abspath(model_dir)
    for name in names
        path = joinpath(directory, name)
        isfile(path) || throw(ArgumentError("Missing local checkpoint file: $path"))
        name == "pytorch_model.bin" || _verify_file(path, hashes[name])
    end
    readjson(file) = JSON.parsefile(joinpath(directory, file))
    return (; directory, identity, vocab = readlines(joinpath(directory, "vocab.txt")),
        config = readjson("config.json"), tokenizer_config = readjson("tokenizer_config.json"),
        special_tokens = readjson("special_tokens_map.json"))
end

"""
    checkpoint_files(checkpoint; cache_dir=nothing, model_dir=nothing,
                     local_files_only=false, weights=true)

Resolve the pinned Rostlab snapshot through HuggingFaceApi.jl and check each
requested file against its SHA-256. `cache_dir` selects a Hub cache root, defaulting
to `PROTBERT_CACHE` or the standard Hugging Face cache. Pass `local_files_only=true`
to require a cache hit, or `model_dir` for a directory of original files on disk.
Set `weights=false` to fetch only the configuration and tokenizer files.
"""
function checkpoint_files(checkpoint::Symbol; cache_dir = nothing, model_dir = nothing,
        local_files_only = false, weights = true)
    files = _checkpoint_files(checkpoint, cache_dir, model_dir, local_files_only, weights)
    weights &&
        _verify_file(joinpath(files.directory, "pytorch_model.bin"), files.identity.weights_sha256)
    return files
end

# Source names and source axes follow the pinned BertForMaskedLM state dictionaries.
# THload materializes row-major Torch matrices as logically indexed StridedViews.
# A Julia dense layer expects (out,in), exactly the *logical* dimensions of PyTorch.
# Only embedding tables change their logical axis order.
function _source_tensor!(state, key, shape)
    haskey(state, key) || throw(ArgumentError("Missing tensor $key"))
    # Remove each entry as we use it. If any keys remain at the end of
    # conversion, the file contains weights we have not accounted for.
    tensor = pop!(state, key)
    tensor isa AbstractArray{Float32} ||
        throw(ArgumentError("$key has unsupported tensor type $(typeof(tensor))"))
    size(tensor) == shape ||
        throw(DimensionMismatch("$key has shape $(size(tensor)); expected $shape"))
    return tensor
end

function _tensor_digest(array::Array{Float32})
    # The inventory schema hashes Float32 in column-major, little-endian byte order.
    bytes = reinterpret(UInt8, vec(array))
    if ENDIAN_BOM != 0x04030201
        bytes = reinterpret(UInt8, htol.(reinterpret(UInt32, vec(array))))
    end
    # IOBuffer reads the reinterpreted array in bounded chunks. Reuse the
    # OpenSSL file hashing path instead of materializing a second byte array.
    return _stream_sha256(IOBuffer(bytes), length(bytes))
end

function _inventory_line(io, src, dst, shape, outshape, operation, digest)
    isnothing(io) && return
    dims(s) = join(s, 'x')
    println(
        io,
        join((src, dst, dims(shape), dims(outshape), "Float32", operation, prod(shape), digest), '\t')
    )
end

function _convert_weights(state, config, io)
    h = config.hidden_size
    if !isnothing(io)
        println(
            io,
            "source\tdestination\tsource_shape\tdestination_shape\tdtype\ttransform\tcount\tdestination_sha256_le_f32_columnmajor"
        )
    end
    function take(src, dst, shape; transpose_table = false)
        # Here state is the dictionary of arrays read from the file. It is separate from
        # Lux's state argument, which holds information carried between model calls.
        raw = _source_tensor!(state, src, shape)
        arr = transpose_table ? Matrix{Float32}(transpose(raw)) : Array(raw)
        op = transpose_table ? "transpose(2,1)" : "identity"
        digest = isnothing(io) ? "" : _tensor_digest(arr)
        _inventory_line(io, src, dst, shape, size(arr), op, digest)
        return arr
    end
    ps = _parameter_tree(take, config)
    (; embedding, mlm) = ps
    # The file names the same learned table twice, once for reading a token and once for
    # scoring it as an answer. Verify both names agree and store just one copy in ps.
    prefix = "cls.predictions."
    for (key, dst, expected, target) in (
        (prefix * "decoder.weight", "embedding.word", transpose(embedding.word), embedding.word),
        (prefix * "decoder.bias", "mlm.bias", mlm.bias, mlm.bias)
    )
        alias = _source_tensor!(state, key, size(expected))
        alias == expected || throw(ArgumentError("Tied checkpoint entry $key differs from $dst"))
        _inventory_line(io, key, dst, size(alias), size(target), "tied reference", "see $dst")
    end
    # Both original .bin files contain these tensors. The encoder and MLM inference
    # graphs (BertForMaskedLM with add_pooling_layer=false) never evaluate them.
    for (key, shape) in (("bert.pooler.dense.weight", (h, h)), ("bert.pooler.dense.bias", (h,)),
        ("cls.seq_relationship.weight", (2, h)), ("cls.seq_relationship.bias", (2,)))
        _source_tensor!(state, key, shape)
        _inventory_line(io, key, "unused", shape, (), "outside encoder and MLM graph", "")
    end
    isempty(state) ||
        throw(ArgumentError("Unexpected source tensors: $(sort!(collect(keys(state))))"))
    return ps
end

# Shared shapes and names for loading and fresh Lux initialization.
# The returned tree is a set of nested named tuples. For example,
# ps.layers[1].query.weight is the first block's query matrix. The caller supplies
# take to read, count or initialize each array from this one description.
function _parameter_tree(take, config)
    h, v, p, s = config.hidden_size, config.vocab_size, config.max_position_embeddings,
    config.type_vocab_size
    n, m = config.num_hidden_layers, config.intermediate_size
    function affine(src, dst, weight_shape)
        return (weight = take(src * ".weight", dst * ".weight", weight_shape),
            bias = take(src * ".bias", dst * ".bias", (first(weight_shape),)))
    end
    base = "bert.embeddings."
    embedding = (
        word = take(base * "word_embeddings.weight", "embedding.word", (v, h); transpose_table = true),
        position = take(
            base * "position_embeddings.weight",
            "embedding.position",
            (p, h);
            transpose_table = true
        ),
        segment = take(
            base * "token_type_embeddings.weight",
            "embedding.segment",
            (s, h);
            transpose_table = true
        ),
        norm = affine(base * "LayerNorm", "embedding.norm", (h,)))

    # The blocks use the same operations but learn different weights. Layer 0 in a checkpoint
    # name becomes layers[1] here. Layer 0 in the public output means the input embeddings.
    layers = ntuple(n) do i
        src = "bert.encoder.layer.$(i - 1)."
        dst = "layers.$i."
        return (query = affine(src * "attention.self.query", dst * "query", (h, h)),
            key = affine(src * "attention.self.key", dst * "key", (h, h)),
            value = affine(src * "attention.self.value", dst * "value", (h, h)),
            out = affine(src * "attention.output.dense", dst * "out", (h, h)),
            attnorm = affine(src * "attention.output.LayerNorm", dst * "attnorm", (h,)),
            up = affine(src * "intermediate.dense", dst * "up", (m, h)),
            down = affine(src * "output.dense", dst * "down", (h, m)),
            ffnorm = affine(src * "output.LayerNorm", dst * "ffnorm", (h,)))
    end
    prefix = "cls.predictions."
    mlm = (transform = affine(prefix * "transform.dense", "mlm.transform", (h, h)),
        norm = affine(prefix * "transform.LayerNorm", "mlm.norm", (h,)),
        bias = take(prefix * "bias", "mlm.bias", (v,)))
    return (; embedding, layers, mlm)
end

function _check_output_path(path::AbstractString, files)
    for name in ("config.json", "vocab.txt", "tokenizer_config.json",
        "special_tokens_map.json", "pytorch_model.bin")
        source = joinpath(files.directory, name)
        if abspath(path) == abspath(source) || Base.samefile(path, source)
            throw(ArgumentError("output path would overwrite checkpoint asset $source"))
        end
    end
    return nothing
end

"""
    load_parameters(files; inventory=nothing)

Convert a verified upstream `pytorch_model.bin` into dense CPU Float32 arrays for Lux.
Pass an inventory output path to record every original tensor, logical axis transformation,
count and destination hash. The MLM decoder shares the input embedding matrix.
"""
function load_parameters(files; inventory = nothing)
    isnothing(inventory) || _check_output_path(inventory, files)
    source = joinpath(files.directory, "pytorch_model.bin")
    # A caller may retain the file descriptor metadata and change files between calls.
    # Verify the exact open stream before parsing.
    state = open(source) do io
        _stream_sha256(io) == files.identity.weights_sha256 ||
            throw(ArgumentError("Checkpoint SHA-256 mismatch: $source"))
        # Hashing read to the end of the stream. Rewind so Pickle.jl
        # can read the original Torch data directly in Julia.
        seekstart(io)
        Pickle.Torch.THload(Pickle.Torch.TorchPickler(), io)
    end
    isnothing(inventory) && return _convert_weights(state, files.config, nothing)
    directory = mkpath(dirname(abspath(inventory)))
    return mktemp(directory) do tmp, io
        ps = _convert_weights(state, files.config, io)
        close(io)
        Base.Filesystem.rename(tmp, inventory)
        ps
    end
end

function _parameter_at(parameters, path)
    for key in split(path, '.')
        parameters = parameters isa NamedTuple ? getproperty(parameters, Symbol(key)) :
                     parameters[parse(Int, key)]
    end
    return parameters
end

# Enumerate the actual tree as well as the expected keys so extra tensors cannot
# travel inside an otherwise correctly hashed archive.
function _native_paths!(paths, x, prefix)
    if x isa AbstractArray{Float32}
        push!(paths, prefix)
    elseif x isa NamedTuple || x isa Tuple
        for (k, v) in pairs(x)
            _native_paths!(paths, v, isempty(prefix) ? string(k) : string(prefix, '.', k))
        end
    else
        throw(ArgumentError("unexpected native parameter node at $prefix"))
    end
    return paths
end

function _check_native(ps, files)
    files.identity.checkpoint === :fine_tuned &&
        throw(
            ArgumentError(
            "pretrained archives accept only original weights. Save updated parameters with JLD2."
        )
        )
    # Check each array against the inventory shipped with the package.
    # A file with the right names and sizes can still contain different learned values.
    inventory = _data_path("$(files.identity.checkpoint).tsv")
    remaining = _native_paths!(Set{String}(), ps, "")
    for row in Iterators.drop(eachline(inventory), 1)
        _, dst, _, shape, _, op, _, hash = split(row, '\t'; keepempty = true)
        op in ("identity", "transpose(2,1)") || continue
        dst in remaining || throw(ArgumentError("Missing native pretrained tensor $dst"))
        delete!(remaining, dst)
        a = _parameter_at(ps, dst)
        required_shape = Tuple(parse.(Int, split(shape, 'x')))
        a isa Array{Float32} && size(a) == required_shape && _tensor_digest(a) == hash ||
            throw(ArgumentError("Invalid native pretrained tensor $dst for $(files.identity.repository)"))
    end
    isempty(remaining) ||
        throw(ArgumentError("Unexpected native tensors: $(sort!(collect(remaining)))"))
    return ps
end

"""
    save_parameters(path, files, parameters)

Atomically save the verified pretrained CPU parameter tree as a JLD2 archive.
The output path must be distinct from all original checkpoint assets.
Native archives store the schema version and exact model identity. A reader validates
individual arrays against the per-checkpoint conversion inventory distributed here.
"""
function save_parameters(path::AbstractString, files, ps)
    _check_output_path(path, files)
    _check_native(ps, files)
    mktemp(mkpath(dirname(abspath(path)))) do tmp, io
        close(io)
        JLD2.jldopen(tmp, "w") do f
            f["schema"] = NATIVE_WEIGHT_SCHEMA
            f["identity"] = files.identity
            f["parameters"] = ps
        end
        Base.Filesystem.rename(tmp, path)
    end
    return path
end

"""
    load_parameters(path::AbstractString, files)

Read and validate a native parameter archive saved by [`save_parameters`](@ref).
Pass the matching checkpoint metadata from [`checkpoint_files`](@ref).
"""
function load_parameters(path::AbstractString, files)
    return JLD2.jldopen(path, "r") do f
        f["schema"] == NATIVE_WEIGHT_SCHEMA ||
            throw(ArgumentError("Unsupported native parameter schema"))
        f["identity"] == files.identity ||
            throw(ArgumentError("Checkpoint/tokenizer/config identity mismatch"))
        _check_native(f["parameters"], files)
    end
end
