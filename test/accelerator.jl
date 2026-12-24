import KernelAbstractions, NNlib
using Statistics: mean

# Passing ordinary arrays runs the portable kernels on the CPU. Device-specific
# dispatch, precision and memory placement are checked in the GPU tests.
# The older 0.9 CPU backend loses thread-local values across kernel barriers.
if isdefined(KernelAbstractions, :POCLBackend)
    @testset "Portable LayerNorm and residual" begin
        x = reshape(sin.(Float32.(1:3072)), 1024, 3)
        x[:, 1] .= 2  # zero variance, so epsilon alone sets the inverse scale
        p = (weight = cos.(Float32.(1:1024)), bias = Float32.(1:1024) ./ 1024)
        epsilon = 1.0f-12
        out = similar(x)
        ProtBERT.accelerator_layernorm!(out, x, p, epsilon)
        KernelAbstractions.synchronize(KernelAbstractions.get_backend(x))
        @test out[:, 1] == p.bias
        expected = ProtBERT.normalize_features(Float64.(x), p, epsilon)
        @test all(isapprox.(out, expected; atol = 2e-6, rtol = 2e-6))

        # The residual may share storage with the result. Training also needs
        # the mean and reciprocal standard deviation of each summed column.
        skip = reverse(x; dims = 1)
        combined = Float64.(x .+ skip)
        mu = mean(combined; dims = 1)
        scale = inv.(sqrt.(mean(abs2, combined .- mu; dims = 1) .+ epsilon))
        stats = similar(x, 2, 3)
        ProtBERT.accelerator_layernorm!(skip, x, p, epsilon, skip, stats)
        KernelAbstractions.synchronize(KernelAbstractions.get_backend(x))
        @test all(isapprox.(stats, vcat(mu, scale); atol = 2e-6, rtol = 2e-6))
        expected = (combined .- mu) .* scale .* p.weight .+ p.bias
        @test all(isapprox.(skip, expected; atol = 2e-6, rtol = 2e-6))
    end

    @testset "Portable softmax over keys" begin
        # Include the 30-token vocabulary, a partial group of workers and both
        # sides of the switch to NNlib's long-column implementation.
        for n in (1, 30, 33, 1024, 1025)
            scores = reshape(sin.(Float32.(1:(6n))), n, 3, 2)
            scores .+= reshape(Float32[-100, 0, 100], 1, 3, 1)
            n > 1 && (scores[1, :, :] .= -floatmax(Float32))
            actual = ProtBERT.accelerator_softmax(scores)
            KernelAbstractions.synchronize(KernelAbstractions.get_backend(scores))
            expected = NNlib.softmax(Float64.(scores); dims = 1)
            @test all(isapprox.(actual, expected; atol = 1e-8, rtol = 2e-6))
            @test all(isapprox.(sum(actual; dims = 1), 1; atol = 2e-6))
        end
    end
end

@testset "Portable batched attention products" begin
    keys = reshape(Float32.(1:24), 3, 4, 2)
    queries = reshape(Float32.(1:12), 3, 2, 2)
    expected = stack(keys[:, :, i]' * queries[:, :, i] for i in 1:2)
    # A view exercises the fallback for storage without a batched BLAS method.
    for k in (keys, view(keys, :, :, :))
        dots = ProtBERT.accelerator_batched_mul(NNlib.batched_transpose(k), queries, k)
        @test dots == expected
    end
end
