"""
    using ProtBERT

Run or fine-tune the Rostlab ProtBert-BFD and ProtBERT masked language models
with native Lux layers. Start with [`tokenize`](@ref) to prepare a sequence or
[`load_pretrained`](@ref) to load a verified checkpoint.
"""
module ProtBERT

import MLDataDevices
using Compat: @compat
import LuxCore
import NNlib
import SpecialFunctions  # activates NNlib.gelu_erf
using Random: AbstractRNG
using Statistics: mean
import SHA

# Each letter in a protein sequence represents an amino acid residue. ProtBERT learned
# to predict hidden letters from the rest of the sequence. It builds a vector of numbers
# for each position using information from both sides. Two A's can end up with different
# vectors because their neighbors differ.

# To follow one prediction, start with tokenize in tokens.jl, then encode in inference.jl.
# In model.jl, bert_forward builds the vectors and optionally scores
# the possible letters at each position. Training uses the same calculation.
include("tokens.jl")
include("weights.jl")
include("model.jl")
include("inference.jl")
include("gradients.jl")
include("training.jl")

# Shared with clients that prepare inputs or cache numerical profiles.
@compat public training_objective
@compat public cpu_math, parameter_snapshot, resolve_device, device_transfer, on_device
@compat public cuda_channel_sum

export tokenize, load_pretrained, encode, embeddings, attentions, masked_logits, predict_masked
export BertEncoder, TokenBatch, OutputCache, inference_input, checkpoint_files
export MLMBatch, training_batch, training_loss, loss_and_gradient, with_parameters
export GradientWorkspace, loss_and_gradient!
export numerical_profile, save_parameters, load_parameters, checkpoint_identity
end
