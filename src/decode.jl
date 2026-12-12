# Decoding the hidden states of new or training data with a trained model.
# MATLAB equivalent: hmmdecode.m.

"""Number of channels the data had before embedding and PCA."""
function raw_channels(hmm::HMM)
    n_embedded_channels = hmm.A === nothing ? hmm.ndim : size(hmm.A, 1)
    return n_embedded_channels ÷ length(hmm.train.embeddedlags)
end

"""
    decode_viterbi(X, T, hmm) -> Vector{Int}

Viterbi path of already preprocessed data `X`, segment by segment.
"""
function decode_viterbi(X::AbstractMatrix, T, hmm::HMM)
    loglik = expected_loglik(X, hmm)
    logP = log.(hmm.P)
    logPi = log.(hmm.Pi)
    vpath = zeros(Int, size(X, 1))
    for segment in segment_ranges(T)
        vpath[segment] .= viterbi(view(loglik, segment, :), logP, logPi)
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
    data, segment_lengths = concatenate_data(X, T)
    n_channels = raw_channels(hmm)
    size(data, 2) == n_channels ||
        throw(DimensionMismatch("model has $n_channels channels, data has $(size(data, 2))"))
    data, segment_lengths = prepare_data(data, segment_lengths, hmm.train;
                                         A = hmm.A, Amean = hmm.Amean)
    if type === :state
        Gamma, _, _, Xi = hsinference(data, segment_lengths, hmm; keep_xi = true)
        return Gamma, Xi
    elseif type in (:sequential, :viterbi)
        return decode_viterbi(data, segment_lengths, hmm)
    else
        throw(ArgumentError("type must be :state, :sequential or :viterbi"))
    end
end
hmmdecode(X, hmm::HMM; kwargs...) = hmmdecode(X, nothing, hmm; kwargs...)
