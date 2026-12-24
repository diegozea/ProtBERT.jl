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
    for field in (p -> p.embedding.word, p -> p.layers[1].attnorm.weight,
        p -> p.layers[1].value.weight, p -> p.mlm.transform.weight, p -> p.mlm.bias)
        w, g = field(reference), field(grad)
        k = argmax(abs.(g))
        old, h = w[k], 1e-5
        w[k] = old + h
        plus = objective64()
        w[k] = old - h
        minus = objective64()
        w[k] = old
        @test isapprox((plus-minus)/(2h), g[k]; atol = 1e-6, rtol = 1e-4)
    end
    ps.mlm.bias .-= 0.1f0 .* grad.mlm.bias
    @test objective() < loss
end
