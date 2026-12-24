using Random: Xoshiro
import ChainRulesCore, LuxCore

@testset "Masked-LM targets" begin
    batch = ProtBERT.training_batch(["MACSV", "PQG"]; masked_positions = [[1, 4], [2]])
    @test batch.count == 3
    @test findall(!=(-100), batch.labels) == [2, 5, 10]
    @test batch.labels[[2, 5, 10]] == [21, 10, 18]
    @test all(==(5), batch.input.ids[[2, 5, 10]])  # Julia index of [MASK]
    @test_throws ArgumentError ProtBERT.training_batch("MA"; masked_positions = Int[])
    tokens = ProtBERT.tokenize("A")
    prepare(v) = ProtBERT.training_batch(tokens, reshape(v, :, 1))
    @test prepare([-100, 6, -100]).labels == [-100, 6, -100]
    @test_throws ArgumentError prepare([6, -100, -100])
    @test_throws ArgumentError prepare([-100, 30, -100])
    @test_throws ArgumentError prepare([-100, -1, -100])
    @test_throws DimensionMismatch prepare([6])
end

@testset "Only labeled tokens contribute to the loss" begin
    # Equal logits give uniform probabilities, even at this large offset.
    # Spread the labels across the CPU reduction's partial sums.
    labels = fill(-100, 258)
    positions = [2, 17, 257]
    labels[positions] = [5, 6, 25]
    logits = fill(1000.0f0, 30, length(labels))
    loss, delta = ProtBERT.mlm_objective(logits, labels, length(positions))
    @test loss ≈ log(30) rtol=1e-6
    @test iszero(delta[:, labels .== -100])
    for j in positions
        expected = fill(1 / 30, 30)
        expected[labels[j] + 1] -= 1
        @test delta[:, j] ≈ expected ./ length(positions) rtol=1e-6
    end
end

@testset "Full-width CPU LayerNorm gradients" begin
    # Ten tokens leave one of the four reduction groups shorter than the rest.
    rng = Xoshiro(7)
    x, dy = randn(rng, Float32, 1024, 10), randn(rng, Float32, 1024, 10)
    p = (weight = randn(rng, Float32, 1024), bias = randn(rng, Float32, 1024))
    y, tape = ProtBERT.norm_step(x, p, 1.0f-12, Val(true))
    dx, grad = ProtBERT.norm_gradient!(copy(dy), p, tape)

    # In Float64, remove the components along the constant and normalized
    # vectors of each column. The optimized kernel combines all three sums.
    centered = x .- mean(Float64.(x); dims = 1)
    sigma = sqrt.(mean(abs2, centered; dims = 1) .+ 1e-12)
    z = centered ./ sigma
    dz = Float64.(dy) .* p.weight
    expected = (dz .- mean(dz; dims = 1) .- z .* mean(z .* dz; dims = 1)) ./ sigma
    @test y ≈ z .* p.weight .+ p.bias rtol=1e-6
    @test dx ≈ expected rtol=1e-6
    @test grad.weight ≈ vec(sum(dy .* z; dims = 2)) rtol=1e-6
    @test grad.bias ≈ vec(sum(Float64.(dy); dims = 2)) rtol=1e-6
end

@testset "CPU bias gradients in both matrix layouts" begin
    # Small integers have exact Float32 sums in every reduction order.
    # Exercise short rows, a partial group and a carry into the next subtotal.
    rng = Xoshiro(12)
    for width in (30, 32), tokens in (5, 35, 257)

        dy = Float32.(rand(rng, -8:8, width, tokens))
        expected = vec(sum(dy; dims = 2))
        @test ProtBERT.bias_gradient(dy) == expected
        @test ProtBERT.inner_bias(permutedims(dy)) == expected
    end
end

@testset "Trainable tied encoder" begin
    @test_throws ArgumentError ProtBERT.BertEncoder(hidden_size = 13)
    @test_throws ArgumentError ProtBERT.BertEncoder(num_hidden_layers = 0)
    model = ProtBERT.BertEncoder(hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 2)
    ps, st = LuxCore.setup(Xoshiro(31), model)
    @test LuxCore.parameterlength(model) == LuxCore.parameterlength(ps)
    @test LuxCore.parameterlength(ProtBERT.BertEncoder()) == 419_933_214
    tokens = ProtBERT.tokenize("L")
    for opts in ((; hidden_layers = (3,)), (; attention_layers = (3,)))
        @test_throws ArgumentError model(ProtBERT.inference_input(tokens; opts...), ps, st)
    end
    @test ps == first(LuxCore.setup(Xoshiro(31), model))
    @test iszero(ps.embedding.word[:, 1])
    @test all(isone, ps.embedding.norm.weight)
    @test ps.layers[1].key.weight !== ps.layers[2].key.weight
    data = ProtBERT.training_batch(["MACSV", "PQG"]; masked_positions = [[1, 4], [2]])
    objective() = ProtBERT.training_loss(model, ps, st, data)
    loss, grad = ProtBERT.loss_and_gradient(model, ps, st, data)
    @test loss == objective()
    @test ProtBERT.training_objective(model, ps, st, data) == (loss, st, (;))
    before = deepcopy(ps)
    workspace = ProtBERT.GradientWorkspace(ps)
    first_step = ProtBERT.loss_and_gradient!(workspace, model, ps, st, data)
    @test first_step == (; loss, gradients = grad)
    fill!(first_step.gradients.embedding.position, NaN32)
    fill!(first_step.gradients.layers[2].query.weight, NaN32)
    next_step = ProtBERT.loss_and_gradient!(workspace, model, ps, st, data)
    @test next_step.gradients == grad
    @test first_step.gradients.layers[2].query.weight === next_step.gradients.layers[2].query.weight
    @test ps == before
    short_model = ProtBERT.BertEncoder(hidden_size = 8, num_hidden_layers = 1, num_attention_heads = 1)
    short_ps, short_st = LuxCore.setup(Xoshiro(2), short_model)
    @test_throws DimensionMismatch ProtBERT.loss_and_gradient!(
        workspace, short_model, short_ps, short_st, data)

    @test !iszero(grad.embedding.word[:, 1])  # decoder contribution to PAD
    @test iszero(grad.embedding.position[:, 8:end])
    @test iszero(grad.embedding.segment[:, 2])
    head = ProtBERT.loss_and_gradient(model, ps, st, data; scope = :head)
    @test head.loss == loss
    @test head.gradients.mlm == grad.mlm
    @test isnothing(head.gradients.embedding) && isnothing(head.gradients.layers)
    @test_throws ArgumentError ProtBERT.loss_and_gradient(model, ps, st, data; scope = :oops)

    value, pullback = ChainRulesCore.rrule(ProtBERT.training_loss, model, ps, st, data)
    @test value == loss
    @test pullback(1.0f0)[3].mlm.bias == grad.mlm.bias
    @test pullback(2.0)[3].mlm.bias ≈ 2.0f0 .* grad.mlm.bias
    @test pullback(ChainRulesCore.ZeroTangent())[3] isa ChainRulesCore.AbstractZero

    # Subtract loss values in Float64. A Float32 loss near 3.4 has too few
    # significant bits for small LayerNorm partials on some BLAS versions.
    as_double(x) = x isa AbstractArray ? Float64.(x) : map(as_double, x)
    reference = as_double(ps)
    objective64() = ProtBERT.training_loss(model, reference, st, data)
    @test objective64() ≈ loss rtol=1e-6
    @test_throws ArgumentError ProtBERT.GradientWorkspace(reference)
    generic = ProtBERT.loss_and_gradient(model, reference, st, data).gradients
    function check_derivative(f, field, gradients)
        w, g = field(reference), field(gradients)
        k = argmax(abs.(g))
        old, h = w[k], 1e-5
        w[k] = old + h
        plus = f()
        w[k] = old - h
        minus = f()
        w[k] = old
        @test isapprox((plus-minus)/(2h), g[k]; atol = 1e-6, rtol = 1e-4)
    end
    for field in (p -> p.embedding.word, p -> p.layers[1].attnorm.weight,
        p -> p.layers[1].value.weight, p -> p.mlm.transform.weight, p -> p.mlm.bias)
        @test field(generic) ≈ field(grad) rtol=1e-4 atol=1e-6
        check_derivative(objective64, field, grad)
    end

    @testset "Custom Lux objectives" begin
        # A single sequence of 35 tokens exercises the transposed key gradient
        # and a partial final group in both softmax and bias reductions.
        input = ProtBERT.inference_input(ProtBERT.tokenize(repeat("MAQ", 11));
            hidden_layers = (1,), attention_layers = (2,), logits = true)
        (out, _), back = ChainRulesCore.rrule(model, input, ps, st)
        z = ChainRulesCore.ZeroTangent()
        @test back(z)[3] isa ChainRulesCore.AbstractZero

        # An asymmetric seed catches swapping query and key in the pullback.
        rng = Xoshiro(25)
        dh = randn(rng, Float32, size(out.last_hidden_state))
        da = randn(rng, Float32, size(out.attentions[2]))
        seed = ChainRulesCore.Tangent{typeof(out)}(; last_hidden_state = dh,
            hidden_states = Dict(1=>dh), attentions = Dict(2=>da))
        g = back((seed, z))[3]
        @test g.mlm isa ChainRulesCore.AbstractZero
        function selected_loss()
            y, _ = model(input, reference, st)
            return sum(dh .* (y.last_hidden_state .+ y.hidden_states[1])) +
                   sum(da .* y.attentions[2])
        end
        check_derivative(selected_loss, p -> p.layers[1].value.weight, g)
        check_derivative(selected_loss, p -> p.layers[2].key.weight, g)

        # Differentiating one logit should update precisely its own decoder bias.
        dl = zero(out.logits)
        dl[5, 2, 1] = 1
        logit_seed = ChainRulesCore.Tangent{typeof(out)}(; logits = dl)
        @test back((logit_seed, z))[3].mlm.bias == dl[:, 2, 1]
    end
    ps.mlm.bias .-= 0.1f0 .* grad.mlm.bias
    @test objective() < loss
end
