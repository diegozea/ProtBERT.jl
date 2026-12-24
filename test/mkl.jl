# Run in an isolated Linux x86_64 environment with the reference MKL_jll.
using LinearAlgebra, Test
import ProtBERT, MKL_jll

@testset "MKL projections and attention" begin
    P = ProtBERT
    backend = Val(:torch_mkl)
    provider, threads = P.blas_identity(), BLAS.get_num_threads()
    @test MKL_jll.is_available()
    @test_throws ArgumentError P.cpu_profile(:torch_mkl, :gpu)

    # MKL can run these small matrix products even on hosts without AVX-512.
    # Small integers give exact Float32 results for every summation order.
    x = Float32[1 -1 0; 2 0 1; 0 3 2; 1 -2 1]
    w = reshape(Float32.(1:16), 4, 4)
    b = Float32[1, -2, 3, -4]
    query = (; weight = w, bias = b)
    key = (; weight = reverse(w; dims = 1), bias = -b)
    ps = (embedding = (word = x,), mlm = (bias = b[1:3],))
    queries = w * x .+ b
    keys = key.weight * x .- b
    @test P.affine(backend, x, query) == queries
    @test P.decode(backend, x, ps) == x' * x .+ ps.mlm.bias
    dy = reverse(x; dims = 1)
    dx, dw = P.affine_gradient(backend, dy, x, query)
    @test dx == w' * dy
    @test dw.weight == dy * x'
    @test_throws DimensionMismatch P.project!(similar(x), backend, x, w, b[1:3])
    @test_throws DimensionMismatch P.product(backend, x, x, false, false)
    @test_throws DimensionMismatch P.product!(similar(x), backend, x, x, false, true)

    # A singleton stores heads interleaved. Check their strides against
    # explicit per-head products and the contiguous path used in training.
    layer = (; query, key, up = query)
    work = P.encoder_workspace(backend, x, layer, 2, 3, 1)
    q = P.project_heads(work, x, layer, Val(:query), 2, 3, 1)
    k = P.project_heads(work, x, layer, Val(:key), 2, 3, 1)
    scores = P.attention_dots(work, k, q)
    @test scores == P.attention_dots(backend, copy(k), copy(q))
    weights = reshape(Float32.(1:18), 3, 3, 2)
    expected = P.attention_values(backend, copy(q), weights)
    for (h, rows) in enumerate((1:2, 3:4))
        @test scores[:, :, h] == keys[rows, :]' * queries[rows, :]
        @test expected[:, :, h] == queries[rows, :] * weights[:, :, h]
    end
    @test P.attention_values(work, q, weights) == expected
    @test P.head_product(backend, q, permutedims(weights, (2, 1, 3)), false, true) == expected
    @test_throws DimensionMismatch P.head_product(backend, q, q, false, false)
    @test P.blas_identity() == provider
    @test BLAS.get_num_threads() == threads
end

@testset "MKL profile selection and masked softmax" begin
    P = ProtBERT
    backend = P.cpu_profile(nothing, :cpu)
    if backend === Val(:default)
        @test_throws "AVX512-SKX" P.cpu_profile(:auto, :cpu)
        @test_throws "AVX512-SKX" P.BertEncoder(cpu_math = :torch_mkl)
    else
        @test backend === P.cpu_profile(:auto, :cpu) === Val(:torch_mkl)
        # Also check the four-lane path used by generic Julia builds.
        ext = Base.get_extension(P, :ProtBERTMKLExt)
        for n in (3, 5, 17)
            scores = reshape(Float32.(1:(2n)), n, 2)
            mask = isodd.(1:n)
            expected = exp.(Float64.(scores) ./ 2) .* mask
            expected ./= sum(expected; dims = 1)
            got = P.masked_softmax(backend, copy(scores), mask, 2.0f0)
            @test got ≈ expected rtol=2e-6
            @test iszero(got[.!mask, :])
            probs = P.token_probabilities(Val(:default), scores)
            @test P.softmax_columns!(copy(scores), ext.exp_column!) ≈ probs rtol=2e-6
            @test P.token_probabilities(backend, scores) ≈ probs rtol=2e-6
        end
    end
end
