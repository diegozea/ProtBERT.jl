# A token is one item the model can read. The first five items have special jobs.
# The rest represent residue letters. IDs start at 0, so [PAD] has ID 0 and lives at VOCAB[1].
const VOCAB = split("[PAD] [UNK] [CLS] [SEP] [MASK] L A G V E S I K R D T P N Q F Y M H C W X U B Z O")
const RESIDUES = join(VOCAB[6:end])
# Tokenization checks the supplied vocabulary against VOCAB once per batch.
# Index the verified residue tokens directly to avoid one String per residue.
const RESIDUE_IDS = ntuple(26) do i
    c = 'A' + (i - 1)
    token = findfirst(==(string(c)), VOCAB)
    Int32(isnothing(token) ? -1 : token - 1)
end

"""
    TokenBatch(input_ids, attention_mask, position_ids, token_type_ids, residue_map, lengths)

CPU metadata with matrix axes (token, batch). Token, position and token-type IDs
are zero-based. Each length includes CLS and SEP and excludes right padding.
The residue map uses positive residue indices and zero for unmapped tokens.
Custom positions, token types and key masks are allowed. Each sequence needs
at least one visible key, and masking a key does not change its sequence length.
"""
struct TokenBatch
    input_ids::Matrix{Int32}
    attention_mask::Matrix{Bool}
    position_ids::Matrix{Int32}
    token_type_ids::Matrix{Int32}
    residue_map::Matrix{Int32}
    lengths::Vector{Int}
end

# Check at use time because callers can mutate the arrays after tokenization.
# The cache serializes the matrices in order, with one shared shape.
function check_batch_shape(batch::TokenBatch)
    dims = size(batch.input_ids)
    for field in (:attention_mask, :position_ids, :token_type_ids, :residue_map)
        size(getfield(batch, field)) == dims ||
            throw(DimensionMismatch("$field must have the same shape as input_ids ($dims)"))
    end
    length(batch.lengths) == dims[2] ||
        throw(DimensionMismatch("expected one length per batch column"))
    return dims
end

function check_batch(batch::TokenBatch)
    tokens, columns = check_batch_shape(batch)
    columns > 0 || throw(ArgumentError("a batch needs at least one sequence"))
    2 <= tokens <= 40000 || throw(ArgumentError("expected 2 to 40000 tokens per column"))
    all(n -> 2 <= n <= tokens, batch.lengths) ||
        throw(ArgumentError("lengths must include CLS and SEP and fit in the token axis"))
    all(any, eachcol(batch.attention_mask)) ||
        throw(ArgumentError("each sequence must have at least one visible attention key"))
    all(in(0:29), batch.input_ids) || throw(ArgumentError("token IDs must be in 0:29"))
    all(in(0:39999), batch.position_ids) || throw(ArgumentError("position IDs must be in 0:39999"))
    all(in(0:1), batch.token_type_ids) || throw(ArgumentError("token type IDs must be in 0:1"))
    all(>=(0), batch.residue_map) || throw(ArgumentError("residue indices must be nonnegative"))
    return nothing
end

function normalize_sequence(seq)
    residues = Char[]
    for c in String(seq)
        isspace(c) && continue
        r = uppercase(c)
        (isascii(c) && r in RESIDUES) || throw(ArgumentError("invalid protein residue $(repr(c))"))
        length(residues) < 39998 ||
            throw(ArgumentError("sequence exceeds 40000 learned positions including CLS and SEP"))
        # Follow the reference preprocessing and use X
        # (unspecified residue) for these four letters.
        push!(residues, r in "UZOB" ? 'X' : r)
    end
    return residues
end

"""
    tokenize(sequence; masked_positions=Int[])
    tokenize(sequences; masked_positions=[Int[] for _ in sequences])

Build a [`TokenBatch`](@ref) from one sequence or a vector of sequences.
Uppercase ASCII residues, ignore whitespace, map U/Z/O/B to X and reject gaps
and unknown characters. Mask positions are one-based residue indices. Each
sequence, including an empty one, receives CLS and SEP. Pad batches on the right.

# Examples

```jldoctest
julia> using ProtBERT

julia> tokens = ProtBERT.tokenize("MaG"; masked_positions=[2]);

julia> Tuple(tokens.input_ids[:, 1])
(2, 21, 4, 7, 3)

julia> Tuple(tokens.residue_map[:, 1])
(0, 1, 2, 3, 0)
```
"""
function tokenize(sequences::AbstractVector; masked_positions = [Int[] for _ in sequences], vocab = VOCAB)
    isempty(sequences) && throw(ArgumentError("a batch needs at least one sequence"))
    length(masked_positions) == length(sequences) ||
        throw(DimensionMismatch("one mask list required per sequence"))
    vocab == VOCAB || throw(ArgumentError("unexpected checkpoint vocabulary"))
    residues = normalize_sequence.(sequences)
    # A batch groups sequences for one model call, one sequence per column. For example,
    # "MAG" becomes [CLS] M A G [SEP]. The extra tokens mark the beginning and end.
    # We add [PAD] after [SEP] in shorter columns so they all have the same length.
    lengths = length.(residues) .+ 2
    n, b = maximum(lengths), length(sequences)
    ids = zeros(Int32, n, b)
    mask = fill(false, n, b)
    mapping = zeros(Int32, n, b)
    for (j, seq) in enumerate(residues)
        k = lengths[j]
        # The zeroes already in ids mean [PAD]. Only real tokens
        # and the two boundary tokens are visible to attention.
        # The residue map stays zero at both boundaries and in padding.
        ids[1, j] = 2
        ids[k, j] = 3
        mask[1:k, j] .= true
        for (i, c) in enumerate(seq)
            ids[i + 1, j] = RESIDUE_IDS[c - 'A' + 1]
            mapping[i + 1, j] = i
        end
        # To hide a letter we replace it with [MASK] (ID 4).
        # Its position still participates in attention. Padding has
        # a different purpose, so its entries in the Boolean mask stay false.
        for i in masked_positions[j]
            i isa Integer && !(i isa Bool) && 1 <= i <= length(seq) ||
                throw(ArgumentError("invalid mask position $i in sequence $j"))
            row = Int(i) + 1
            ids[row, j] == 4 && throw(ArgumentError("duplicate mask position in sequence $j"))
            ids[row, j] = 4
        end
    end
    # Positions count from zero in every column. BERT can distinguish two segments in one
    # input, but here each protein is a single segment, so every token has type zero.
    return TokenBatch(
        ids, mask, repeat(Int32.(0:(n - 1)), 1, b), zeros(Int32, n, b), mapping, lengths)
end
tokenize(seq::AbstractString; masked_positions = Int[], vocab = VOCAB) = tokenize(
    [seq]; masked_positions = [masked_positions], vocab)
