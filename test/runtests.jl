# Tests for HMMMAR.jl: the forward-backward and Viterbi recursions, the KL
# divergences, training on simulated data, decoding, time-delay embedding,
# PCA, the state statistics and the beta-burst pipeline.
#
#   julia --project=. -e 'using Pkg; Pkg.test()'

using HMMMAR
using Test
using LinearAlgebra, Random, Statistics
using SpecialFunctions: loggamma

const H = HMMMAR

"""Every ordering of the numbers 1 to K."""
function permutations_of(K)
    K == 1 && return [[1]]
    orderings = Vector{Vector{Int}}()
    for shorter in permutations_of(K - 1), position in 1:K
        push!(orderings, [shorter[1:(position - 1)]; K; shorter[position:end]])
    end
    return orderings
end

"""
Fraction of time points where the estimated state sequence matches the true
one, under the relabelling of the K states that matches best.
"""
function best_accuracy(estimated, truth, K)
    maximum(mean(estimated .== [relabel[s] for s in truth]) for relabel in permutations_of(K))
end

"""
Simulated data from a 3-state, 4-channel Gaussian HMM with sticky
transitions. Returns `(X, true_path, T, P, means, covs)`.
"""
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
        # MATLAB counts visits that touch a segment edge.
        lt = getStateLifeTimes(vpath, T; K = 3)
        @test lt[1] == [2, 1, 2]
        @test lt[2] == [3]
        @test lt[3] == [2]
        @test getStateLifeTimes(vpath, T; K = 3, threshold = 2)[1] == [2, 2]
        it = getStateIntervalTimes(vpath, T; K = 3)
        @test it[1] == [3]        # gaps before the first / after the last visit are not counted
        @test isempty(it[2]) && isempty(it[3])
        G = [0.9 0.1; 0.5 0.5; 0.8 0.2; 0.1 0.9; 0.7 0.3]
        @test getStateLifeTimes(G, [5])[1] == [1, 1, 1]
        @test getStateIntervalTimes(G, [5])[1] == [1, 1]
        @test vpath_from_gamma([0.9 0.1; 0.2 0.8]) == [1, 2]
    end

    @testset "initGamma_random" begin
        G = initGamma_random([200, 300], 4, 10.0; rng = MersenneTwister(13))
        @test size(G) == (500, 4)
        @test all(isapprox.(sum(G; dims = 2), 1))
    end

    @testset "time-delay embedding" begin
        X = reshape(collect(1.0:20.0), 10, 2)
        X[:, 2] .*= 100
        Xe, Te = embeddata(X, [6, 4], [-1, 0, 1])
        @test Te == [4, 2]
        # Column (c-1)*L + l holds channel c shifted by lags[l]: Xe[t] = X[t - lag].
        @test Xe[1, :] == [3.0, 2.0, 1.0, 1300.0, 1200.0, 1100.0]
        @test Xe[4, 1:3] == [6.0, 5.0, 4.0]
        @test Xe[5, 1:3] == [9.0, 8.0, 7.0]         # second segment starts afresh
        @test_throws ArgumentError embeddata(X, [6, 4], -3:3)

        # padGamma restores the original length, padding with segment means.
        opts = H.checkoptions(HMMOptions(K = 2, embeddedlags = -1:1), 1)
        G = [1.0 0; 0 1; 1 0; 1 0; 0 1; 0 1]
        Gp = padGamma(G, [6, 4], opts)
        @test size(Gp) == (10, 2)
        @test Gp[1, :] ≈ [0.75, 0.25] && Gp[2:5, :] == G[1:4, :] && Gp[6, :] ≈ [0.75, 0.25]
        @test Gp[7, :] ≈ [0, 1] && Gp[10, :] ≈ [0, 1]
    end

    # Two zero-mean AR(1) regimes with the same variance but opposite
    # autocorrelation: only distinguishable through their temporal structure.
    function sim_ar_regimes(n, seed)
        rng = MersenneTwister(seed)
        x = zeros(n); s = zeros(Int, n); state = 1; phi = (0.9, -0.9)
        for t in 2:n
            rand(rng) < 0.01 && (state = 3 - state)
            s[t] = state
            x[t] = phi[state] * x[t - 1] + sqrt(1 - phi[state]^2) * randn(rng)
        end
        s[1] = s[2]
        return x, s
    end

    @testset "TDE-HMM separates spectrally different states" begin
        x, s = sim_ar_regimes(6000, 21)
        T = fill(1000, 6)
        lags = -3:3
        hmm, Gamma, Xi, vpath, fe = hmmmar(x, T; K = 2, embeddedlags = lags,
                                           rng = MersenneTwister(22))
        @test hmm.train.zeromean && hmm.train.covtype === :full
        @test hmm.ndim == 7
        @test size(Gamma, 1) == sum(T) - 6 * length(T)
        @test all(diff(fe) .<= 1e-8 * abs(fe[end]))
        Gp = padGamma(Gamma, T, hmm)
        @test size(Gp, 1) == sum(T)
        # compare on the embedded (unpadded) samples
        keep = reduce(vcat, [r[4:(end - 3)] for r in H.segment_ranges(T)])
        @test best_accuracy(vpath, s[keep], 2) > 0.9
        # a non-embedded Gaussian HMM cannot tell them apart
        _, _, _, vp0 = hmmmar(x, T; K = 2, rng = MersenneTwister(22))
        @test best_accuracy(vp0, s, 2) < 0.75
        # decoding reproduces training output
        @test hmmdecode(x, T, hmm; type = :viterbi) == vpath
        @test_throws ArgumentError hmmmar(x, T; K = 2, embeddedlags = lags, covtype = :diag)
    end

    @testset "TDE with PCA" begin
        x, s = sim_ar_regimes(6000, 23)
        X = hcat(x, 0.5 .* x .+ 0.1 .* randn(MersenneTwister(1), 6000))
        T = fill(1500, 4)
        hmm, Gamma, Xi, vpath = hmmmar(X, T; K = 2, embeddedlags = -3:3, pca = 4,
                                       rng = MersenneTwister(24))
        @test hmm.ndim == 4 && size(hmm.A) == (14, 4)
        keep = reduce(vcat, [r[4:(end - 3)] for r in H.segment_ranges(T)])
        @test best_accuracy(vpath, s[keep], 2) > 0.9
        G2, _ = hmmdecode(X, T, hmm)
        @test G2 ≈ Gamma
        @test_throws DimensionMismatch hmmdecode(x, T, hmm)
        hmmv, = hmmmar(X, T; K = 2, embeddedlags = -3:3, pca = 0.9, rng = MersenneTwister(24))
        @test 1 <= hmmv.ndim < 14
    end

    @testset "dropstates" begin
        X, v, T = sim3(T = fill(500, 2))
        Xtwo = X[v .!= 3, :]
        hmm, Gamma, = hmmmar(Xtwo, [size(Xtwo, 1)]; K = 6, dropstates = true,
                             DirichletDiag = 100, rng = MersenneTwister(25))
        @test hmm.K < 6
        @test size(Gamma, 2) == hmm.K
        @test length(hmm.state) == hmm.K && size(hmm.P) == (hmm.K, hmm.K)
        @test all(isapprox.(sum(Gamma; dims = 2), 1))
    end

    @testset "downsampling and wavelets" begin
        fs = 500
        t = (0:(5fs - 1)) ./ fs
        x = sin.(2pi * 5 .* t) .+ 0.5 .* sin.(2pi * 120 .* t)   # 120 Hz is above the new Nyquist
        Xd, Td = downsampledata(reshape(x, :, 1), [length(x)], 100, fs)
        @test Td == [500] && size(Xd) == (500, 1)
        td = (0:499) ./ 100
        mid = 50:450
        @test maximum(abs.(Xd[mid, 1] .- sin.(2pi * 5 .* td[mid]))) < 0.05

        freqs = cwt_frequencies(100)
        @test freqs[1] < 50 && issorted(freqs; rev = true)
        @test freqs[1] / freqs[11] ≈ 2           # 10 voices per octave
        # A sinusoid at a grid frequency has wavelet amplitude ≈ its amplitude.
        f0 = freqs[findfirst(f -> f < 20, freqs)]
        y = 3 .* cos.(2pi * f0 .* (0:999) ./ 100)
        W = cwt_morlet(y, 100, [f0])
        @test mean(abs.(W[1, 200:800])) ≈ 3 rtol = 0.02
        env = band_envelope(y, 100)
        @test all(env .> 0)
        @test HMMMAR.kurtosis(randn(MersenneTwister(2), 100_000)) ≈ 3 atol = 0.05
        @test HMMMAR.dummy_trials(1030, 400, 24) == [400, 400, 230]
        @test HMMMAR.dummy_trials(810, 400, 24) == [400, 410]
    end

    @testset "beta-burst pipeline" begin
        fs = 500; n = 60 * fs
        data = zeros(2, n); truth = falses(2, n)
        for r in 1:2
            rng = MersenneTwister(30 + r)
            t = (0:(n - 1)) ./ fs
            b = falses(n); i = 1
            while true
                i += rand(rng, 200:600); L = rand(rng, 50:150)
                i + L > n && break
                b[i:(i + L - 1)] .= true; i += L
            end
            data[r, :] .= 0.5 .* randn(rng, n) .+ 2 .* b .* sin.(2pi * 20 .* t)
            truth[r, :] .= b
        end
        res = hmm_burst_detect_and_stats(data, fs; K = 2, verbose = false, seed = 3)
        @test size(res.stats) == (4, 4)
        @test size(res.burst_mask) == (2, 6000)
        @test res.fs == 100 && sum(res.T) == 6000
        for r in 1:2
            tb = truth[r, 1:5:end]
            m = res.burst_mask[r, :]
            @test mean(m[tb]) > 0.85                # most true burst samples detected
            @test mean(.!m[.!tb]) > 0.65            # most non-burst samples rejected
            @test res.corr_vals[r] > 0.5
        end
        # true bursts last 100-300 ms at about 1.4 per second
        @test all(100 .< res.burst_dur .< 500)
        @test all(0.7 .< res.burst_rate .< 2.5)
        @test res.stats[1, 1] ≈ mean(res.burst_dur)
    end
    @testset "beta-burst pipeline: a constant offset changes nothing" begin
        # resampling treats the signal as 0 outside the recording, so an
        # offset left in would make a step at both ends
        fs = 500
        signal = randn(MersenneTwister(6), 1, 30 * fs)
        stats(data) = hmm_burst_detect_and_stats(data, fs; verbose = false, seed = 1).stats
        @test isapprox(stats(signal .+ 200), stats(signal); rtol = 1e-6, nans = true)
    end
    @testset "beta-burst pipeline: bad regions do not stop the others" begin
        fs = 100; n = 60 * fs
        rng = MersenneTwister(5)
        t = (0:(n - 1)) ./ fs
        good = randn(rng, n)
        data = vcat(good', zeros(1, n), [NaN; randn(rng, n - 1)]', sin.(2pi * 20 .* t)')
        res = hmm_burst_detect_and_stats(data, fs; verbose = false, seed = 1)
        @test res.failed == [false, true, true, false]
        @test res.failure_reason[2] == "data are constant"
        @test occursin("NaN", res.failure_reason[3])
        @test res.failure_reason[1] == "" && res.failure_reason[4] == ""
        @test isfinite(res.burst_dur[1]) && res.n_states[1] > 1
        @test all(isnan, res.burst_dur[2:3]) && res.hmm[2] === nothing
        # a pure rhythm has no bursts: the HMM keeps one state and that is
        # reported as collapsed, not as a failure
        @test res.collapsed[4] && res.n_states[4] == 1 && isnan(res.burst_dur[4])
        @test res.stats[1, 1] ≈ res.burst_dur[1]

        # an error inside the HMM fit is caught per region, with its message
        res = hmm_burst_detect_and_stats(good', fs; verbose = false,
                                         hmm_options = (cyc = 0,))
        @test res.failed == [true]
        @test occursin("cyc must be at least 1", res.failure_reason[1])
        @test all(isnan, res.stats)
    end
end
