using HMMMAR
using Test
using LinearAlgebra, Random, Statistics
using SpecialFunctions: loggamma

const H = HMMMAR

# Accuracy of a state sequence against the truth, up to relabelling.
function permutations_of(K)
    K == 1 && return [[1]]
    out = Vector{Vector{Int}}()
    for p in permutations_of(K - 1), i in 1:K
        push!(out, [p[1:(i - 1)]; K; p[i:end]])
    end
    return out
end
function best_accuracy(est, truth, K)
    maximum(mean(est .== [p[s] for s in truth]) for p in permutations_of(K))
end

function sim3(; T = fill(1000, 5), seed = 1)
    rng = MersenneTwister(seed)
    P = [0.96 0.02 0.02; 0.02 0.96 0.02; 0.02 0.02 0.96]
    Pi = fill(1 / 3, 3)
    means = [[2.0, 0, 0, 0], [0, 2.0, 0, 0], [-2.0, 0, -2, 0]]
    covs = [Matrix(1.0I, 4, 4), [1 0.6 0 0; 0.6 1 0 0; 0 0 1 0; 0 0 0 1.0],
            0.5 * Matrix(1.0I, 4, 4)]
    X, v = simhmm(T, P, Pi, means, covs; rng)
    return X, v, T, P, means, covs
end

@testset "HMMMAR.jl" begin

    @testset "KL divergences" begin
        @test H.dirichlet_kl([2.0, 3.0], [2.0, 3.0]) ≈ 0 atol = 1e-12
        @test H.dirichlet_kl([5.0, 1.0, 2.0], [1.0, 1.0, 1.0]) > 0
        @test H.gamma_kl(3.0, 2.0, 3.0, 2.0) ≈ 0 atol = 1e-12
        @test H.gamma_kl(10.0, 2.0, 1.0, 1.0) > 0
        B = [2.0 0.3; 0.3 1.0]
        @test H.wishart_kl(5.0, B, 5.0, B) ≈ 0 atol = 1e-10
        @test H.wishart_kl(50.0, 3B, 2.0, Matrix(1.0I, 2, 2)) > 0
        # A 1-d Wishart(ν, rate b) is a Gamma(ν/2, rate b/2).
        @test H.wishart_kl(7.0, fill(3.0, 1, 1), 2.0, fill(0.5, 1, 1)) ≈
              H.gamma_kl(3.5, 1.5, 1.0, 0.25) rtol = 1e-10
        # Expected log-determinant agrees in the same 1-d case.
        @test H.expected_logdet(WishartPosterior(7.0, fill(3.0, 1, 1))) ≈
              H.expected_logdet(GammaPosterior(3.5, [1.5])) rtol = 1e-10
        @test H.gauss_kl_diagprior([0.0, 0], Matrix(1.0I, 2, 2), [0.0, 0], [1.0, 1]) ≈ 0 atol = 1e-12
    end

    @testset "forward-backward matches brute force" begin
        rng = MersenneTwister(3)
        n, K = 5, 2
        logB = randn(rng, n, K)
        Pt = rand(rng, K, K)          # deliberately unnormalised
        pit = rand(rng, K)
        Gamma, Xisum, logZ, Xi = H.forward_backward(logB, Pt, pit; keep_xi = true)
        Z = 0.0
        G = zeros(n, K)
        Xs = zeros(K, K)
        for idx in Iterators.product(ntuple(_ -> 1:K, n)...)
            s = collect(idx)
            w = pit[s[1]] * exp(logB[1, s[1]])
            for t in 2:n
                w *= Pt[s[t - 1], s[t]] * exp(logB[t, s[t]])
            end
            Z += w
            for t in 1:n
                G[t, s[t]] += w
            end
            for t in 1:(n - 1)
                Xs[s[t], s[t + 1]] += w
            end
        end
        @test logZ ≈ log(Z) rtol = 1e-10
        @test Gamma ≈ G ./ Z rtol = 1e-8
        @test Xisum ≈ Xs ./ Z rtol = 1e-8
        @test dropdims(sum(Xi; dims = 1); dims = 1) ≈ Xisum
        # Viterbi equals the best sequence by enumeration.
        lP = log.(Pt); lPi = log.(pit)
        best = argmax(idx -> begin
                s = collect(idx)
                lPi[s[1]] + logB[1, s[1]] + sum(lP[s[t - 1], s[t]] + logB[t, s[t]] for t in 2:n)
            end, collect(Iterators.product(ntuple(_ -> 1:K, n)...)))
        @test H.viterbi(logB, lP, lPi) == collect(best)
    end

    @testset "expected log-likelihood is exact (Monte Carlo)" begin
        rng = MersenneTwister(4)
        X, v, T = sim3(T = [300])
        hmm, = hmmmar(X, T; K = 3, rng, standardise = false, initrep = 1, cyc = 5)
        # Give state 1 a posterior with integer Wishart shape so it can be
        # sampled exactly with the Bartlett decomposition.
        d = hmm.ndim; nu = 9
        B = [2.0 0.3 0 0; 0.3 1.5 0 0; 0 0 1 0.2; 0 0 0.2 1] .* nu
        hmm.state[1] = GaussianState([0.5, -0.2, 0.1, 0.0], 0.05 * [1 0.2 0 0; 0.2 1 0 0; 0 0 1 0; 0 0 0 1.0],
                                     WishartPosterior(nu, B))
        x = X[1:1, :]
        L = H.expected_loglik(x, hmm)
        st = hmm.state[1]
        Lv = cholesky(Symmetric(inv(B))).L
        Ls = cholesky(Symmetric(st.mean_S)).L
        acc = 0.0; nsamp = 200_000
        for _ in 1:nsamp
            A = zeros(d, d)
            for i in 1:d
                A[i, i] = sqrt(sum(abs2, randn(rng, nu - i + 1)))
                for j in 1:(i - 1)
                    A[i, j] = randn(rng)
                end
            end
            Lam = Lv * A * A' * Lv'
            mu = st.mean_mu + Ls * randn(rng, d)
            r = vec(x) - mu
            acc += -0.5 * d * log(2pi) + 0.5 * logdet(Lam) - 0.5 * dot(r, Lam * r)
        end
        @test acc / nsamp ≈ L[1, 1] atol = 0.02
    end

    @testset "recovers simulated states ($covtype)" for covtype in (:full, :diag, :sharedfull, :shareddiag)
        X, v, T = sim3()
        hmm, Gamma, Xi, vpath, fe = hmmmar(X, T; K = 3, covtype, rng = MersenneTwister(2))
        @test hmm.train.covtype === covtype
        @test size(Gamma) == (sum(T), 3)
        @test all(isapprox.(sum(Gamma; dims = 2), 1))
        @test size(Xi) == (sum(T) - length(T), 3, 3)
        @test best_accuracy(vpath, v, 3) > 0.95
        @test best_accuracy(vpath_from_gamma(Gamma), v, 3) > 0.95
        # The free energy never increases (up to round-off).
        @test all(diff(fe) .<= 1e-8 * abs(fe[end]))
        @test all(isapprox.(sum(hmm.P; dims = 2), 1))
        @test minimum(diag(hmm.P)) > 0.9
    end

    @testset "recovers means and covariances" begin
        X, v, T, P, means, covs = sim3(T = fill(2000, 4))
        hmm, Gamma, Xi, vpath, fe = hmmmar(X, T; K = 3, standardise = false,
                                           rng = MersenneTwister(5))
        for k in 1:3
            j = argmax([mean(vpath[v .== k] .== kk) for kk in 1:3])
            @test maximum(abs.(getMean(hmm, j) .- means[k])) < 0.1
            @test maximum(abs.(getFuncConn(hmm, j)[1] .- covs[k])) < 0.1
        end
        @test fe[end] ≈ hmmfe(X, T, hmm) rtol = 1e-8
    end

    @testset "zeromean: states that differ only in covariance" begin
        rng = MersenneTwister(6)
        P = [0.97 0.03; 0.03 0.97]
        covs = [[1 0.8; 0.8 1.0], [1 -0.8; -0.8 1.0]]
        X, v = simhmm(fill(1500, 3), P, [0.5, 0.5], [zeros(2), zeros(2)], covs; rng)
        hmm, Gamma, Xi, vpath, fe = hmmmar(X, fill(1500, 3); K = 2, zeromean = true,
                                           rng = MersenneTwister(7))
        @test all(getMean(hmm, k) == zeros(2) for k in 1:2)
        @test best_accuracy(vpath, v, 2) > 0.9
        @test all(diff(fe) .<= 1e-8 * abs(fe[end]))
    end

    @testset "data formats and decoding" begin
        X, v, T = sim3(T = [800, 600, 700])
        hmm, Gamma, Xi, vpath, fe = hmmmar(X, T; K = 3, rng = MersenneTwister(8))
        # Vector-of-matrices input gives the same result with the same rng.
        segs = [X[r, :] for r in H.segment_ranges(T)]
        hmm2, Gamma2 = hmmmar(segs; K = 3, rng = MersenneTwister(8))
        @test Gamma2 ≈ Gamma
        # Decoding the training data reproduces the outputs.
        G, Xd = hmmdecode(X, T, hmm)
        @test G ≈ Gamma
        @test Xd ≈ Xi
        @test hmmdecode(X, T, hmm; type = :viterbi) == vpath
        # Decoding new data from the same process.
        Xn, vn = simhmm([1000], hmm.P, hmm.Pi,
                        [getMean(hmm, k) for k in 1:3], [getFuncConn(hmm, k)[1] for k in 1:3];
                        rng = MersenneTwister(9))
        vnew = hmmdecode(Xn, [1000], hmm; type = :sequential)
        @test length(vnew) == 1000
        @test_throws DimensionMismatch hmmdecode(Xn[:, 1:2], [1000], hmm)
        @test_throws ArgumentError hmmmar(X, T; K = 3, covtype = :banana)
        @test_throws DimensionMismatch hmmmar(X, [10, 10]; K = 3)
    end

    @testset "single state and single channel" begin
        rng = MersenneTwister(10)
        x = randn(rng, 500) .* 2 .+ 1
        hmm, Gamma, Xi, vpath, fe = hmmmar(x, [500]; K = 1, standardise = false)
        @test hmm.train.covtype === :diag
        @test all(Gamma .≈ 1)
        @test getMean(hmm, 1)[1] ≈ mean(x) atol = 0.05
        @test sqrt(getFuncConn(hmm, 1)[1][1]) ≈ std(x) atol = 0.1
    end

    @testset "simulation from a trained model" begin
        X, v, T = sim3(T = [3000])
        hmm, = hmmmar(X, T; K = 3, rng = MersenneTwister(11))
        Xs, vs = simhmmmar([5000], hmm; rng = MersenneTwister(12))
        @test size(Xs) == (5000, 4)
        @test all(1 .<= vs .<= 3)
    end

    @testset "analysis utilities" begin
        vpath = [1, 1, 2, 2, 2, 1, 3, 3, 1, 1]
        T = [6, 4]
        fo = getFractionalOccupancy(vpath, T; K = 3)
        @test fo ≈ [3/6 3/6 0; 2/4 0 2/4]
        sr = getSwitchingRate(vpath, T; K = 3)
        @test sr ≈ [2 / 5, 1 / 3]
        lt = getStateLifeTimes(vpath, T, 3)
        @test lt[2] == [3]        # visits touching a segment edge are dropped
        @test isempty(lt[3])  # both visits in segment 2 touch an edge
        @test isempty(lt[1])
        @test getStateLifeTimes([1, 2, 2, 1], [4], 2)[2] == [2]
        @test vpath_from_gamma([0.9 0.1; 0.2 0.8]) == [1, 2]
    end

    @testset "initGamma_random" begin
        G = initGamma_random([200, 300], 4, 10.0; rng = MersenneTwister(13))
        @test size(G) == (500, 4)
        @test all(isapprox.(sum(G; dims = 2), 1))
    end
end
