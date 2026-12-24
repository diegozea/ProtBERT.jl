# A Lux call looks like model(input, parameters, state).
# This bundle keeps the model, its learned numbers and its state together.
# Load it once and pass a new input to encode for each prediction.
struct Pretrained{M, P, S, F, D}
    model::M
    parameters::P
    state::S
    files::F
    device::D
    precision::Symbol
end

# Keep REPL output, log messages and nested displays independent of model size.
function Base.show(io::IO, enc::Pretrained)
    name = enc.files.identity.checkpoint
    print(io, "ProtBERT encoder ", name, " (", length(enc.parameters.layers),
        " layers, ", enc.model.heads, " heads, ", enc.device, ", ", enc.precision, ")")
end

# Val(:native), for example, carries the choice in its Julia type. This lets Julia
# select a specialized method. Here we recover the symbol for display and cache keys.
profile_symbol(::Val{profile}) where {profile} = profile

"""
    cpu_math(encoder)

Return the resolved CPU arithmetic, either `:default` or `:torch_mkl`.
After automatic verification this reports the selected implementation.
"""
cpu_math(enc::Pretrained) = profile_symbol(enc.model.backend)

include("devices.jl")

# A symbolic GPU selection keeps its public spelling. Follow the actual
# parameter array for later calls, even if the caller switches devices.
function model_device(enc::Pretrained)
    word = enc.parameters.embedding.word
    if word isa Matrix{Float32}
        enc.device === :cpu || throw(ArgumentError("CPU parameters require a CPU device"))
        return :cpu
    end
    if enc.device isa Symbol
        enc.device === :gpu || throw(ArgumentError("accelerator parameters require a GPU device"))
        return MLDataDevices.get_device(word)
    end
    return enc.device
end

# A contiguous row-major export keeps the same logical (out, in) matrices.
# Repack once, leaving the tied embedding/decoder table and all vectors alone.
_row_major(x::AbstractMatrix) = transpose(permutedims(x))
_row_major(x::AbstractVector) = x
_row_major(x::Union{Tuple, NamedTuple}) = map(_row_major, x)
function row_major_projections(ps)
    return (; ps.embedding, layers = _row_major(ps.layers), mlm = _row_major(ps.mlm))
end
projection_layout(ps) = first(ps.layers).query.weight isa LinearAlgebra.Transpose ? :row_major :
                        :column_major

"""
    load_pretrained(checkpoint=:prot_bert_bfd; device=:cpu, cache_dir=nothing, model_dir=nothing,
        local_files_only=false, native_file=nothing, inventory=nothing,
        cpu_math=nothing, gpu_math=:native, projection_layout=:column_major)

Load verified `:prot_bert_bfd` or `:prot_bert` weights. The returned object exposes
`model`, `parameters`, `state`, `files`, `device` and `precision`. Set `cache_dir` to
a Hugging Face Hub cache root, or set `model_dir` to the local directory of original
files to bypass the Hub. Pass a native Lux device to select a
specific accelerator, or use `:cpu`, `:gpu`, or `:auto`. Load its backend package first.
Use `inventory` to write a TSV during upstream weight conversion. A `native_file`
already contains converted weights and cannot be combined with `inventory`.

On Linux x86-64 with AVX-512 SKX and MKL_jll 2022.2.0+0 loaded, the CPU
default selects four-thread MKL and verifies the encoder against 18 PyTorch
tensor hashes. Otherwise it uses Julia's active BLAS. A failed tensor check
always raises an error. Use `cpu_math=:auto` to require verified MKL or
`cpu_math=:default` to force Julia's active BLAS. The expert setting
`cpu_math=:torch_mkl` skips the tensor checks. MKL thread settings are local
to each product. Inspect the result with [`cpu_math`](@ref).

On CUDA, `gpu_math=:native` uses NNlib's exact GELU. Use `gpu_math=:pytorch`
for PyTorch's Float32 order of operations. Both use the active CUDA toolkit.
The bitwise reference tests also select CUDA 12.1 in the test environment.
For CUDA inference, `projection_layout=:row_major` reproduces the storage of a
contiguous PyTorch export. This can change cuBLAS accumulation order. Keep the
original `:column_major` layout for the Rostlab checkpoints and for training.
"""
function load_pretrained(checkpoint::Symbol = :prot_bert_bfd; device = :cpu,
        cache_dir = nothing, model_dir = nothing,
        local_files_only = false, native_file = nothing, inventory = nothing, cpu_math = nothing, gpu_math = :native,
        projection_layout = :column_major)
    isnothing(native_file) || isnothing(inventory) ||
        throw(ArgumentError("inventory requires original checkpoint conversion, not native_file"))
    dev = resolve_device(device)
    backend = cpu_profile(cpu_math, dev)
    gpu_math in (:native, :pytorch) ||
        throw(ArgumentError("gpu_math must be :native or :pytorch"))
    projection_layout in (:column_major, :row_major) ||
        throw(ArgumentError("projection_layout must be :column_major or :row_major"))
    if !(dev === :gpu || dev isa MLDataDevices.CUDADevice)
        gpu_math === :native ||
            throw(ArgumentError("gpu_math=:pytorch requires a native CUDA GPU"))
        projection_layout === :column_major ||
            throw(ArgumentError("projection_layout=:row_major requires a native CUDA GPU"))
    end
    # Both file formats lead to the same named collection of arrays.
    # A native archive saves the work of converting the original checkpoint on each load.
    files = _checkpoint_files(
        checkpoint, cache_dir, model_dir, local_files_only, isnothing(native_file))
    if isnothing(native_file)
        ps = load_parameters(files; inventory)
    else
        ps = load_parameters(native_file, files)
        files = merge(files, (; native_file = abspath(native_file)))
    end
    # Move all the weights together. Later calls only have
    # to move the much smaller batch of token IDs and masks.
    if dev !== :cpu
        ps = device_transfer(dev)(ps)
        dev isa MLDataDevices.AbstractGPUDevice &&
            (dev = MLDataDevices.get_device(ps.embedding.word))
    end
    target = dev === :gpu ? MLDataDevices.get_device(ps.embedding.word) : dev
    params = on_device(target) do
        projection_layout === :row_major ? row_major_projections(ps) : ps
    end
    # The empty named tuple (;) is the Lux state. All learned values live in params. The small
    # constant is the original model's safeguard against division by zero in normalization.
    enc = Pretrained(
        BertEncoder(files, Int(files.config.num_attention_heads), 1.0f-12, backend, Val(gpu_math)),
        params,
        (;),
        files,
        dev,
        :float32
    )
    backend === Val(:torch_mkl) && cpu_math !== :torch_mkl && verify_cpu_reference(enc)
    return enc
end

# Recheck at load only. An immutable backend on the Lux layer keeps selection
# out of the hot path and does not share decisions across checkpoints or hosts.
function verify_cpu_reference(enc, path = _data_path("cpu_reference.toml"))
    id = enc.files.identity
    reference = TOML.parsefile(path)[String(id.checkpoint)]
    reference["revision"] == id.revision || error("CPU reference checkpoint mismatch")
    probes = reference["probes"]
    for name in ("tokens17", "1vii", "1ubq")
        probe = probes[name]
        y = encode(enc, probe["sequences"]; hidden_layers = (0, 1),
            attention_layers = (1, 30), logits = true)
        # PyTorch's row-major (batch, head, query, key) is contiguous in
        # Julia (key, query, head, batch) order. Hidden and MLM already agree.
        tensors = (
            hidden_0 = y.hidden_states[0], hidden_1 = y.hidden_states[1], hidden_30 = y.last_hidden_state,
            attention_1 = permutedims(y.attentions[1], (3, 2, 1, 4)),
            attention_30 = permutedims(y.attentions[30], (3, 2, 1, 4)), logits = y.logits
        )
        # Compare the exact bytes with saved results for these examples.
        # Even a change in the last bit changes the digest, so
        # this check is stricter than comparing predicted letters.
        for (key, tensor) in pairs(tensors)
            _tensor_digest(tensor) == probe[String(key)] || error(
                "CPU bitwise verification failed for $(id.checkpoint) at $name/$key. " *
                "No verified configuration selected."
            )
        end
    end
    return nothing
end

"""
    OutputCache(max_bytes)

Caller-owned bounded FIFO cache of inference outputs. Treat cached tensors and
loaded parameters as read-only. Call empty!(cache) after modifying either.
"""
mutable struct OutputCache
    limit::Int
    bytes::Int
    entries::Dict{Tuple, Tuple{Any, Int}}
    order::Vector{Tuple}
    lock::ReentrantLock
    function OutputCache(max_bytes::Integer)
        max_bytes >= 0 || throw(ArgumentError("cache size must be nonnegative"))
        new(max_bytes, 0, Dict{Tuple, Tuple{Any, Int}}(), Tuple[], ReentrantLock())
    end
end

function Base.empty!(c::OutputCache)
    lock(c.lock) do
        empty!(c.entries)
        empty!(c.order)
        c.bytes = 0
    end
    return c
end

"""
    numerical_profile(encoder)

Describe the floating-point implementation and device owning the pretrained arrays.
The CUDA profile records the runtime, compiler, projection layout and GELU choice. CPU
profiles record the BLAS provider and CPU target active in this process.
"""
function numerical_profile(enc::Pretrained)
    dev = model_device(enc)
    common = (; precision = enc.precision, cpu_math = cpu_math(enc),
        gpu_math = profile_symbol(enc.model.activation), julia = string(VERSION),
        nnlib = string(pkgversion(NNlib)))
    if dev === :cpu
        blas = cpu_math(enc) === :torch_mkl ? "MKL 2022.2.0" :
               string(LinearAlgebra.BLAS.get_config())
        return merge(
            common,
            (;
                device = "cpu",
                processor = String(Sys.CPU_NAME),
                blas,
                blas_threads = blas_threads(enc.model.backend)
            )
        )
    elseif dev isa MLDataDevices.CUDADevice
        ext = Base.get_extension(@__MODULE__, :ProtBERTCUDAExt)
        return merge(common, ext.device_info(dev), (;
            projection_layout = projection_layout(enc.parameters)))
    end
    return merge(common, (; device = string(dev)))
end

# Julia 1.13 recreates the BLAS config and its thousands of symbol names
# on every call. Capture just the two Float32 multiply targets used by the
# CPU encoder. These addresses are only meaningful inside this process.
@static if VERSION < v"1.13.0-DEV"
    blas_identity() = LinearAlgebra.BLAS.get_config()
else
    function blas_identity()
        abi = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64
        return (LinearAlgebra.BLAS.lbt_get_forward("sgemm_", abi),
            LinearAlgebra.BLAS.lbt_get_forward("sgemv_", abi))
    end
end

# The same letters can give different results with different
# positions, visible tokens or weights. Include the requested layers
# too, since a cached final vector cannot recover earlier ones.
function cache_key(enc, b, hs, att, logits)
    dims = check_batch_shape(b)
    cudnn = (enc.device === :gpu || enc.device isa MLDataDevices.CUDADevice) &&
            !isnothing(Base.get_extension(NNlib, :NNlibCUDACUDNNExt))
    # libblastrampoline permits changing the active CPU provider at run time.
    # MKL uses its own fixed local count, independent of the ambient BLAS.
    math_identity = if enc.device === :cpu
        provider = cpu_math(enc) === :torch_mkl ? nothing : blas_identity()
        (provider, blas_threads(enc.model.backend))
    else
        (profile_symbol(enc.model.activation), projection_layout(enc.parameters))
    end
    # Keep immutable request metadata as a tuple. Hash just the mutable inputs,
    # avoiding display formatting and copies of large arrays on cache hits.
    arrays = (
        b.input_ids, b.position_ids, b.token_type_ids, b.attention_mask, b.residue_map, b.lengths)
    io = IOBuffer(sizehint = sum(sizeof, arrays))
    for arr in arrays
        write(io, arr)
    end
    digest = bytes2hex(SHA.sha256(take!(io)))
    return (enc.files.identity, enc.device, enc.precision, enc.model.backend, math_identity, cudnn,
        objectid(enc.parameters.embedding.word), dims, hs, att, logits, digest)
end

function output_bytes(result)
    bytes = sizeof(result.last_hidden_state)
    for hidden in values(result.hidden_states)
        bytes += sizeof(hidden)
    end
    for attention in values(result.attentions)
        bytes += sizeof(attention)
    end
    return isnothing(result.logits) ? bytes : bytes + sizeof(result.logits)
end
output_bytes(result::AbstractArray) = sizeof(result)

# One cache may hold both full encodings and individual attention layers,
# potentially from different devices. Recover the backend type at the lookup.
cache_value(value, word, mode) = value
cache_value(value, ::Matrix{Float32}, ::Bool) = value::CPUEncoding
cache_value(value, ::Matrix{Float32}, ::Symbol) = value::Array{Float32, 4}

function cached_output(compute, cache, enc, batch, hs, att, mode)
    result = lookup_or_compute(compute, cache, enc, batch, hs, att, mode)
    return cache_value(result, enc.parameters.embedding.word, mode)
end

function lookup_or_compute(compute, cache, enc, batch, hs, att, mode)
    isnothing(cache) && return compute()
    cache.limit == 0 && return compute()
    key = cache_key(enc, batch, hs, att, mode)
    entry = lock(() -> get(cache.entries, key, nothing), cache.lock)
    isnothing(entry) || return first(entry)
    # Leave the lock free while running the model. Another task may finish the same request
    # first, so check again before storing. Evict the oldest entries until the new one fits.
    result = compute()
    n = output_bytes(result)
    n > cache.limit && return result
    lock(cache.lock) do
        haskey(cache.entries, key) && return
        while cache.bytes + n > cache.limit
            old = popfirst!(cache.order)
            cache.bytes -= pop!(cache.entries, old)[2]
        end
        cache.entries[key] = (result, n)
        push!(cache.order, key)
        cache.bytes += n
    end
    return result
end

"""
    encode(encoder, input; hidden_layers=(), attention_layers=(), logits=false, cache=nothing)

Accept a sequence, vector of sequences or [`TokenBatch`](@ref). The last hidden
state has axes (feature, token, batch). Layer zero contains normalized embeddings.
Hidden and attention maps are keyed by encoder layer (1–30). Full attention
has axes (head, query, key, batch) and includes CLS, SEP and any padding.
Set `logits=true` to also evaluate the tied decoder.
"""
function encode(
        enc::Pretrained,
        batch::TokenBatch;
        hidden_layers = (),
        attention_layers = (),
        logits = false,
        cache = nothing
)
    # Materialize once so a single-pass iterator describes the same request to
    # the cache and to the model.
    hidden = check_layers(hidden_layers, 0:30)
    attention = check_layers(attention_layers, 1:30)
    # Julia passes the do block as the first argument of cached_output. The block contains
    # the expensive part of the call, so a cache hit can skip both transfer and computation.
    return cached_output(cache, enc, batch, hidden, attention, Bool(logits)) do
        dev = model_device(enc)
        on_device(dev) do
            input = inference_input(batch; device = dev, hidden_layers = hidden,
                attention_layers = attention, logits)
            # Lux returns (output, new_state). The encoder has no changing
            # state during inference, so only the output is needed here.
            first(enc.model(input, enc.parameters, enc.state))
        end
    end
end
encode(enc::Pretrained, seq; kwargs...) = encode(enc, tokenize(seq; vocab = enc.files.vocab); kwargs...)
asbatch(enc, b::TokenBatch) = b
asbatch(enc, seq) = tokenize(seq; vocab = enc.files.vocab)

"""
    embeddings(encoder, input; residues_only=false, cache=nothing)

Return the final hidden states with axes (feature, token, batch).
Set `residues_only=true` for one feature × residue matrix per sequence.
Pass a string, a vector of sequences or a [`TokenBatch`](@ref).
"""
Base.@constprop :aggressive function embeddings(enc, input; residues_only = false, kwargs...)
    b = asbatch(enc, input)
    x = encode(enc, b; kwargs...).last_hidden_state
    residues_only || return x
    return on_device(model_device(enc)) do
        # Use each sequence's own length to drop [CLS], [SEP] and any padding.
        # The remaining matrices may have different numbers of columns.
        [x[:, 2:(n - 1), j] for (j, n) in enumerate(b.lengths)]
    end
end

"""
    attentions(encoder, input; layer=30, residues_only=false, cache=nothing)

Return the attention probabilities of one layer with axes (head, query, key, batch).
The computation stops once those probabilities are available. With
`residues_only=true`, return one array per sequence, dropping special tokens
and padding after softmax without renormalizing.
"""
Base.@constprop :aggressive function attentions(
        enc, input; layer = 30, residues_only = false, cache = nothing)
    b = asbatch(enc, input)
    i = only(check_layers((layer,), 1:length(enc.parameters.layers)))
    a = cached_output(cache, enc, b, (), (i,), :attention_only) do
        dev = model_device(enc)
        on_device(dev) do
            input = inference_input(b; device = dev)
            selected_attention(enc.model, input, enc.parameters, i)
        end
    end
    residues_only || return a
    return on_device(model_device(enc)) do
        # Remove the boundary tokens from both the query and key axes. The kept weights
        # still describe the original full sequence, so their sum can be less than one.
        [a[:, 2:(n - 1), 2:(n - 1), j] for (j, n) in enumerate(b.lengths)]
    end
end

"""
    masked_logits(encoder, input; cache=nothing)

Return decoder scores before softmax for all tokens with axes
(vocabulary, token, batch). To retrieve probabilities at specific
masked positions, use [`predict_masked`](@ref).
"""
function masked_logits(enc, input; cache = nothing)
    return something(encode(enc, asbatch(enc, input); logits = true, cache).logits)
end

"""
    predict_masked(encoder, batch::TokenBatch; cache=nothing)
    predict_masked(encoder, sequences; masked_positions, cache=nothing)

Predict the token at each masked residue. Supply a batch containing masks or
use the one-based residue positions accepted by [`tokenize`](@ref). At least
one mask is required. Each result contains the batch index, residue index,
top token and a CPU probability vector in `encoder.files.vocab` order.
"""
function predict_masked(enc, b::TokenBatch; cache = nothing)
    # Token ID 4 marks a hidden letter. For each such token, softmax compares vocabulary
    # entries at that position. Attention uses a different softmax that compares positions.
    indices = findall(==(4), b.input_ids)
    isempty(indices) && throw(ArgumentError("pass a batch containing masked residue positions"))
    return on_device(model_device(enc)) do
        probs = token_probabilities(enc.model.backend, masked_logits(enc, b; cache))
        return map(indices) do idx
            i, j = Tuple(idx)
            # Copy just this position's probabilities to the CPU. The residue map
            # converts the token row back to the original position in the protein.
            p = Array(probs[:, i, j])
            (; batch = j, residue = Int(b.residue_map[i, j]),
                token = enc.files.vocab[argmax(p)], probabilities = p)
        end
    end
end
predict_masked(enc, seq; masked_positions, kwargs...) = predict_masked(
    enc, tokenize(seq; masked_positions, vocab = enc.files.vocab); kwargs...)
