# State decoding on new or training data (hmmdecode.m).

"""Number of channels of the data before embedding and PCA."""
function raw_channels(hmm::HMM)
    d = hmm.A === nothing ? hmm.ndim : size(hmm.A, 1)
    return d ÷ length(hmm.train.embeddedlags)
end

function decode_viterbi(X::AbstractMatrix, T, hmm::HMM)
    L = expected_loglik(X, hmm)
    logP = log.(hmm.P)
    logPi = log.(hmm.Pi)
    vpath = zeros(Int, size(X, 1))
    for r in segment_ranges(T)
        vpath[r] .= viterbi(view(L, r, :), logP, logPi)
    end
    return vpath
end

"""
    hmmdecode(X, T, hmm; type = :state)

Decode the states of data `X` (with segment lengths `T`) under a trained
model, as `hmmdecode.m`.

- `type = :state` (MATLAB `type = 0`): returns `(Gamma, Xi)`, the state
  probabilities and the joint probabilities of consecutive states.
- `type = :sequential` or `:viterbi` (MATLAB `type = 1`): returns the
  Viterbi path as a vector of state indices.

The data go through the same preprocessing as in training (standardisation,
embedding, PCA with the training loadings). With `embeddedlags` the output is
shorter than the data; see `padGamma`.
"""
function hmmdecode(X, T, hmm::HMM; type::Symbol = :state)
    Xm, Tv = concatenate_data(X, T)
    nch = raw_channels(hmm)
    size(Xm, 2) == nch ||
        throw(DimensionMismatch("model has $nch channels, data has $(size(Xm, 2))"))
    Xm, Tv = prepare_data(Xm, Tv, hmm.train; A = hmm.A, Amean = hmm.Amean)
    if type === :state
        Gamma, _, _, Xi = hsinference(Xm, Tv, hmm; keep_xi = true)
        return Gamma, Xi
    elseif type in (:sequential, :viterbi)
        return decode_viterbi(Xm, Tv, hmm)
    else
        throw(ArgumentError("type must be :state, :sequential or :viterbi"))
    end
end
hmmdecode(X, hmm::HMM; kwargs...) = hmmdecode(X, nothing, hmm; kwargs...)
