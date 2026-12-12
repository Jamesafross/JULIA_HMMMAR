# Simulating data from a Gaussian HMM, for tests and sanity checks.
# MATLAB equivalents: simhmmmar.m and simgauss.m.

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
    segment_lengths = T isa Integer ? [T] : collect(Int, T)
    n_states = length(Pi)
    size(P) == (n_states, n_states) || throw(DimensionMismatch("P must be K × K"))
    length(means) == n_states == length(covs) || throw(DimensionMismatch("need K means and covs"))
    n_channels = length(means[1])
    cov_factors = [cholesky(Symmetric(Matrix{Float64}(c))).L for c in covs]
    # Cumulative probabilities, so a uniform draw picks the next state.
    cumulative_P = cumsum(P ./ sum(P; dims = 2); dims = 2)
    cumulative_Pi = cumsum(Pi ./ sum(Pi))
    X = zeros(sum(segment_lengths), n_channels)
    vpath = zeros(Int, sum(segment_lengths))
    for segment in segment_ranges(segment_lengths)
        state = min(searchsortedfirst(cumulative_Pi, rand(rng)), n_states)
        for t in segment
            if t > first(segment)
                state = min(searchsortedfirst(view(cumulative_P, state, :), rand(rng)), n_states)
            end
            vpath[t] = state
            X[t, :] .= means[state] .+ cov_factors[state] * randn(rng, n_channels)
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
