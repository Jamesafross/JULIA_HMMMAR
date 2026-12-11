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

# Binary state-activation matrix from a Viterbi path or thresholded Gamma.
function state_mask(G, K, threshold_Gamma)
    if G isa AbstractVector{<:Integer}
        K === nothing && (K = maximum(G))
        return [G[t] == k for t in eachindex(G), k in 1:K]
    end
    return G .> threshold_Gamma
end

# Lengths of the runs of `value` in g.
function run_lengths(g::AbstractVector{Bool}, value::Bool)
    runs = Int[]
    n = length(g)
    t = 1
    while t <= n
        if g[t] == value
            s = t
            while t <= n && g[t] == value
                t += 1
            end
            push!(runs, t - s)
        else
            t += 1
        end
    end
    return runs
end

"""
    getStateLifeTimes(Gamma_or_vpath, T; K = nothing, threshold = 0,
                      threshold_Gamma = 2/3) -> Vector{Vector{Int}}

Durations (in samples) of every visit to each state, pooled over segments
(getStateLifeTimes.m). With state probabilities, a state is "on" where
Γ > `threshold_Gamma`; with a Viterbi path, where it is the decoded state.
Visits shorter than `threshold` samples are ignored. As in MATLAB, visits that
touch a segment boundary are counted. Divide by `Fs` to get seconds.
"""
function getStateLifeTimes(G, T; K = nothing, threshold::Integer = 0,
                           threshold_Gamma::Real = 2 / 3)
    M = state_mask(G, K, threshold_Gamma)
    Tv = T isa Integer ? [T] : collect(Int, T)
    sum(Tv) == size(M, 1) || throw(DimensionMismatch("sum(T) does not match the state time course"))
    out = [Int[] for _ in 1:size(M, 2)]
    for r in segment_ranges(Tv), k in axes(M, 2)
        length(r) == 1 && continue
        append!(out[k], filter(>=(threshold), run_lengths(view(M, r, k), true)))
    end
    return out
end

"""
    getStateIntervalTimes(Gamma_or_vpath, T; K = nothing, threshold = 0,
                          threshold_Gamma = 2/3) -> Vector{Vector{Int}}

Durations (in samples) of the gaps between consecutive visits to each state
(getStateIntervalTimes.m). Gaps before the first visit and after the last
visit in a segment are not counted.
"""
function getStateIntervalTimes(G, T; K = nothing, threshold::Integer = 0,
                               threshold_Gamma::Real = 2 / 3)
    M = state_mask(G, K, threshold_Gamma)
    Tv = T isa Integer ? [T] : collect(Int, T)
    sum(Tv) == size(M, 1) || throw(DimensionMismatch("sum(T) does not match the state time course"))
    out = [Int[] for _ in 1:size(M, 2)]
    for r in segment_ranges(Tv), k in axes(M, 2)
        g = view(M, r, k)
        first_on = findfirst(g); last_on = findlast(g)
        (first_on === nothing || first_on == last_on) && continue
        append!(out[k], filter(>=(threshold), run_lengths(view(g, first_on:last_on), false)))
    end
    return out
end

"""
    padGamma(Gamma, T, hmm_or_options)

Pad state time courses from a time-delay embedded model back to the length
of the original data (padGamma.m): each segment is padded at the start and
end with its mean state probabilities. `T` is the original segment lengths.
"""
padGamma(Gamma::AbstractMatrix, T, hmm::HMM) = padGamma(Gamma, T, hmm.train)
function padGamma(Gamma::AbstractMatrix, T, opts::HMMOptions)
    Tv = T isa Integer ? [T] : collect(Int, T)
    lo, hi = embedding_offsets(opts)
    lo + hi == 0 && return copy(Gamma)
    Ts = Tv .- (lo + hi)
    sum(Ts) == size(Gamma, 1) ||
        throw(DimensionMismatch("Gamma has $(size(Gamma, 1)) rows; expected $(sum(Ts))"))
    K = size(Gamma, 2)
    out = zeros(sum(Tv), K)
    for (r1, r2) in zip(segment_ranges(Ts), segment_ranges(Tv))
        g = view(Gamma, r1, :)
        mg = mean(g; dims = 1)
        o = view(out, r2, :)
        o[1:lo, :] .= mg
        o[(lo + 1):(lo + length(r1)), :] .= g
        o[(lo + length(r1) + 1):end, :] .= mg
    end
    return out
end
