# Summaries of a trained model (state means, covariances, transitions) and
# of state time courses (fractional occupancy, switching rate, life times,
# interval times). MATLAB equivalents: utils/analysis/*.m and padGamma.m.
#
# Most functions accept either state probabilities `Gamma` (time × K) or a
# Viterbi path (a vector of state indices).

"""Posterior mean of state k's mean vector (getMean.m)."""
getMean(hmm::HMM, k::Integer) = copy(hmm.state[k].mean_mu)

"""
    getFuncConn(hmm, k) -> (covmat, corrmat)

Covariance and correlation matrices of state k (getFuncConn.m). For full
covariances this is the mean of the implied inverse-Wishart, rate/(shape-d-1);
for diagonal ones rate/(shape-1).
"""
function getFuncConn(hmm::HMM, k::Integer)
    precision = state_precision(hmm, k)
    n_channels = hmm.ndim
    if precision isa WishartPosterior
        denominator = precision.shape - n_channels - 1
        # With very little data, fall back to inv(E[Λ]).
        denominator > 0 || (denominator = precision.shape)
        covmat = precision.rate ./ denominator
    else
        covmat = Matrix(Diagonal(precision.rate ./ max(precision.shape - 1, eps())))
    end
    covmat = (covmat + covmat') / 2
    stds = sqrt.(diag(covmat))
    corrmat = covmat ./ (stds * stds')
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

"""Most probable state at each time point, from state probabilities."""
vpath_from_gamma(Gamma::AbstractMatrix) = [argmax(view(Gamma, t, :)) for t in axes(Gamma, 1)]

"""
    as_gamma(Gamma_or_vpath, K) -> Matrix

State probabilities as a (time × K) matrix. A Viterbi path is turned into
one-hot rows; `K = nothing` takes the largest state in the path.
"""
as_gamma(Gamma::AbstractMatrix, K) = Gamma
function as_gamma(vpath::AbstractVector{<:Integer}, K)
    K === nothing && (K = maximum(vpath))
    Gamma = zeros(length(vpath), K)
    for (t, state) in enumerate(vpath)
        Gamma[t, state] = 1.0
    end
    return Gamma
end

"""Segment lengths as a vector, whether given as one number or several."""
as_lengths(T) = T isa Integer ? [T] : collect(Int, T)

"""
    getFractionalOccupancy(Gamma, T; K = nothing) -> (N × K)

Fraction of time spent in each state, per segment (getFractionalOccupancy.m).
`Gamma` may also be a Viterbi path.
"""
function getFractionalOccupancy(Gamma, T; K = nothing)
    probs = as_gamma(Gamma, K)
    segments = segment_ranges(as_lengths(T))
    return reduce(vcat, [mean(view(probs, segment, :); dims = 1) for segment in segments])
end

"""
    getSwitchingRate(Gamma, T; K = nothing) -> Vector

Average amount of state change per time point, per segment
(getSwitchingRate.m): mean over t of Σₖ |Γₜₖ - Γₜ₋₁ₖ| / 2.
"""
function getSwitchingRate(Gamma, T; K = nothing)
    probs = as_gamma(Gamma, K)
    segments = segment_ranges(as_lengths(T))
    return [mean(sum(abs.(diff(probs[segment, :]; dims = 1)); dims = 2)) / 2
            for segment in segments]
end

"""
    state_mask(Gamma_or_vpath, K, threshold_Gamma) -> BitMatrix-like

(time × K) true/false matrix of when each state is "on": where it is the
decoded state of a Viterbi path, or where its probability exceeds
`threshold_Gamma`.
"""
function state_mask(Gamma_or_vpath, K, threshold_Gamma)
    if Gamma_or_vpath isa AbstractVector{<:Integer}
        vpath = Gamma_or_vpath
        K === nothing && (K = maximum(vpath))
        return [vpath[t] == k for t in eachindex(vpath), k in 1:K]
    end
    return Gamma_or_vpath .> threshold_Gamma
end

"""
    run_lengths(is_on, value) -> Vector{Int}

Lengths of the runs of consecutive entries equal to `value` in `is_on`,
e.g. `run_lengths([1, 1, 0, 1], true) == [2, 1]`.
"""
function run_lengths(is_on::AbstractVector{Bool}, value::Bool)
    runs = Int[]
    n = length(is_on)
    t = 1
    while t <= n
        if is_on[t] == value
            run_start = t
            while t <= n && is_on[t] == value
                t += 1
            end
            push!(runs, t - run_start)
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
function getStateLifeTimes(Gamma_or_vpath, T; K = nothing, threshold::Integer = 0,
                           threshold_Gamma::Real = 2 / 3)
    is_on = state_mask(Gamma_or_vpath, K, threshold_Gamma)
    segment_lengths = as_lengths(T)
    sum(segment_lengths) == size(is_on, 1) ||
        throw(DimensionMismatch("sum(T) does not match the state time course"))
    lifetimes = [Int[] for _ in 1:size(is_on, 2)]
    for segment in segment_ranges(segment_lengths), k in axes(is_on, 2)
        length(segment) == 1 && continue
        visits = run_lengths(view(is_on, segment, k), true)
        append!(lifetimes[k], filter(>=(threshold), visits))
    end
    return lifetimes
end

"""
    getStateIntervalTimes(Gamma_or_vpath, T; K = nothing, threshold = 0,
                          threshold_Gamma = 2/3) -> Vector{Vector{Int}}

Durations (in samples) of the gaps between consecutive visits to each state
(getStateIntervalTimes.m). Gaps before the first visit and after the last
visit in a segment are not counted.
"""
function getStateIntervalTimes(Gamma_or_vpath, T; K = nothing, threshold::Integer = 0,
                               threshold_Gamma::Real = 2 / 3)
    is_on = state_mask(Gamma_or_vpath, K, threshold_Gamma)
    segment_lengths = as_lengths(T)
    sum(segment_lengths) == size(is_on, 1) ||
        throw(DimensionMismatch("sum(T) does not match the state time course"))
    intervals = [Int[] for _ in 1:size(is_on, 2)]
    for segment in segment_ranges(segment_lengths), k in axes(is_on, 2)
        state_on = view(is_on, segment, k)
        first_on = findfirst(state_on)
        last_on = findlast(state_on)
        (first_on === nothing || first_on == last_on) && continue
        gaps = run_lengths(view(state_on, first_on:last_on), false)
        append!(intervals[k], filter(>=(threshold), gaps))
    end
    return intervals
end

"""
    padGamma(Gamma, T, hmm_or_options)

Pad state time courses from a time-delay embedded model back to the length
of the original data (padGamma.m): each segment is padded at the start and
end with its mean state probabilities. `T` is the original segment lengths.
"""
padGamma(Gamma::AbstractMatrix, T, hmm::HMM) = padGamma(Gamma, T, hmm.train)
function padGamma(Gamma::AbstractMatrix, T, opts::HMMOptions)
    original_lengths = as_lengths(T)
    lost_at_start, lost_at_end = embedding_offsets(opts)
    lost_at_start + lost_at_end == 0 && return copy(Gamma)
    embedded_lengths = original_lengths .- (lost_at_start + lost_at_end)
    sum(embedded_lengths) == size(Gamma, 1) || throw(DimensionMismatch(
        "Gamma has $(size(Gamma, 1)) rows; expected $(sum(embedded_lengths))"))
    padded = zeros(sum(original_lengths), size(Gamma, 2))
    for (short, full) in zip(segment_ranges(embedded_lengths), segment_ranges(original_lengths))
        segment_gamma = view(Gamma, short, :)
        mean_gamma = mean(segment_gamma; dims = 1)
        out = view(padded, full, :)
        out[1:lost_at_start, :] .= mean_gamma
        out[(lost_at_start + 1):(lost_at_start + length(short)), :] .= segment_gamma
        out[(lost_at_start + length(short) + 1):end, :] .= mean_gamma
    end
    return padded
end
