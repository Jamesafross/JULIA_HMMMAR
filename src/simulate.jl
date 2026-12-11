# Simulation of data from a Gaussian HMM (simhmmmar.m, simgauss.m).

"""
    simhmm(T, P, Pi, means, covs; rng) -> (X, vpath)

Simulate from a Gaussian HMM with transition matrix `P`, initial-state
probabilities `Pi`, per-state mean vectors `means[k]` and covariance matrices
`covs[k]`. `T` is a vector of segment lengths; each segment starts afresh
from `Pi`. Returns the (sum(T) × ndim) data and the true state sequence.
"""
function simhmm(T, P::AbstractMatrix, Pi::AbstractVector,
                means::AbstractVector, covs::AbstractVector;
                rng::AbstractRNG = Random.default_rng())
    Tv = T isa Integer ? [T] : collect(Int, T)
    K = length(Pi)
    size(P) == (K, K) || throw(DimensionMismatch("P must be K × K"))
    length(means) == K == length(covs) || throw(DimensionMismatch("need K means and covs"))
    d = length(means[1])
    chols = [cholesky(Symmetric(Matrix{Float64}(c))).L for c in covs]
    cP = cumsum(P ./ sum(P; dims = 2); dims = 2)
    cPi = cumsum(Pi ./ sum(Pi))
    X = zeros(sum(Tv), d)
    vpath = zeros(Int, sum(Tv))
    for r in segment_ranges(Tv)
        s = min(searchsortedfirst(cPi, rand(rng)), K)
        for t in r
            t > first(r) && (s = min(searchsortedfirst(view(cP, s, :), rand(rng)), K))
            vpath[t] = s
            X[t, :] .= means[s] .+ chols[s] * randn(rng, d)
        end
    end
    return X, vpath
end

"""
    simhmmmar(T, hmm; rng) -> (X, vpath)

Simulate data from a trained model using its posterior means (as
`simhmmmar.m`). The data are on the scale the model was trained on
(standardised if `standardise = true`).
"""
function simhmmmar(T, hmm::HMM; rng::AbstractRNG = Random.default_rng())
    means = [getMean(hmm, k) for k in 1:hmm.K]
    covs = [getFuncConn(hmm, k)[1] for k in 1:hmm.K]
    return simhmm(T, hmm.P, hmm.Pi, means, covs; rng)
end
