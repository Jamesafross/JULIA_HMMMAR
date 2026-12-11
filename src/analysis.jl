# Summary statistics of trained models and state time courses
# (utils/analysis in the MATLAB toolbox).

"""Posterior mean of state k's mean vector (getMean.m)."""
getMean(hmm::HMM, k::Integer) = copy(hmm.state[k].mean_mu)

"""
    getFuncConn(hmm, k) -> (covmat, corrmat)

Covariance and correlation matrices of state k (getFuncConn.m). For full
covariances this is the mean of the implied inverse-Wishart, rate/(shape-d-1);
for diagonal ones rate/(shape-1).
"""
function getFuncConn(hmm::HMM, k::Integer)
    p = state_precision(hmm, k)
    d = hmm.ndim
    if p isa WishartPosterior
        denom = p.shape - d - 1
        denom > 0 || (denom = p.shape)  # fall back to inv(E[Λ]) with very little data
        covmat = p.rate ./ denom
    else
        covmat = Matrix(Diagonal(p.rate ./ max(p.shape - 1, eps())))
    end
    covmat = (covmat + covmat') / 2
    s = sqrt.(diag(covmat))
    corrmat = covmat ./ (s * s')
    return covmat, corrmat
end

"""Transition matrix, optionally without self-transitions (getTransProbs.m)."""
function getTransProbs(hmm::HMM; remove_diagonal::Bool = true)
    P = copy(hmm.P)
    if remove_diagonal
        P[diagind(P)] .= 0
        normalise_rows!(P)
    end
    return P
end

"""Hard state assignment from state probabilities."""
vpath_from_gamma(Gamma::AbstractMatrix) = [argmax(view(Gamma, t, :)) for t in axes(Gamma, 1)]

# Accept either Gamma (n × K) or a vpath, returning a probability matrix.
as_gamma(G::AbstractMatrix, K) = G
function as_gamma(v::AbstractVector{<:Integer}, K)
    K === nothing && (K = maximum(v))
    G = zeros(length(v), K)
    for (t, s) in enumerate(v)
        G[t, s] = 1.0
    end
    return G
end

"""
    getFractionalOccupancy(Gamma, T; K = nothing) -> (N × K)

Fraction of time spent in each state, per segment (getFractionalOccupancy.m).
`Gamma` may also be a Viterbi path.
"""
function getFractionalOccupancy(Gamma, T; K = nothing)
    G = as_gamma(Gamma, K)
    Tv = T isa Integer ? [T] : collect(Int, T)
    return reduce(vcat, [mean(view(G, r, :); dims = 1) for r in segment_ranges(Tv)])
end

"""
    getSwitchingRate(Gamma, T; K = nothing) -> Vector

Average amount of state change per time point, per segment
(getSwitchingRate.m): mean over t of Σₖ |Γₜₖ - Γₜ₋₁ₖ| / 2.
"""
function getSwitchingRate(Gamma, T; K = nothing)
    G = as_gamma(Gamma, K)
    Tv = T isa Integer ? [T] : collect(Int, T)
    return [mean(sum(abs.(diff(G[r, :]; dims = 1)); dims = 2)) / 2 for r in segment_ranges(Tv)]
end

"""
    getStateLifeTimes(vpath, T, K) -> Vector{Vector{Int}}

Durations (in samples) of every visit to each state, pooled over segments
(getStateLifeTimes.m). Visits cut by a segment boundary are dropped, as in
MATLAB's default.
"""
function getStateLifeTimes(vpath::AbstractVector{<:Integer}, T, K::Integer)
    Tv = T isa Integer ? [T] : collect(Int, T)
    lifetimes = [Int[] for _ in 1:K]
    for r in segment_ranges(Tv)
        v = vpath[r]
        start = 1
        for t in 2:(length(v) + 1)
            if t > length(v) || v[t] != v[start]
                if start > 1 && t <= length(v)
                    push!(lifetimes[v[start]], t - start)
                end
                start = t
            end
        end
    end
    return lifetimes
end
getStateLifeTimes(Gamma::AbstractMatrix, T, K::Integer = size(Gamma, 2)) =
    getStateLifeTimes(vpath_from_gamma(Gamma), T, K)
