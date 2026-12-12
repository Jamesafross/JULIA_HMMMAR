# Getting data into shape before training or decoding.
#
# As in the MATLAB toolbox, data are one (sum(T) × ndim) matrix with a vector
# T of segment lengths (one segment per session or trial). A vector of
# matrices, one per segment, is also accepted. The steps follow hmmmar.m:
# standardise each segment, time-delay embed, PCA, standardise the PCs.

"""
    concatenate_data(X, T) -> (data, segment_lengths)

Return the data as one `Float64` matrix and a vector of segment lengths.
`X` may be a matrix (with `T` given, or `T = nothing` for one segment), a
vector (one channel), or a vector of matrices, one per segment (then `T`
must be `nothing`).
"""
function concatenate_data(X::AbstractMatrix, T::AbstractVector{<:Integer})
    sum(T) == size(X, 1) ||
        throw(DimensionMismatch("sum(T) = $(sum(T)) but X has $(size(X, 1)) rows"))
    all(>(1), T) || throw(ArgumentError("every segment needs at least 2 time points"))
    return Matrix{Float64}(X), collect(Int, T)
end
concatenate_data(X::AbstractMatrix, T::Integer) = concatenate_data(X, [T])
concatenate_data(X::AbstractMatrix, ::Nothing) = concatenate_data(X, [size(X, 1)])
concatenate_data(X::AbstractVector{<:Real}, T) = concatenate_data(reshape(X, :, 1), T)
function concatenate_data(X::AbstractVector{<:AbstractVecOrMat}, ::Nothing)
    segments = [x isa AbstractVector ? reshape(x, :, 1) : x for x in X]
    return concatenate_data(reduce(vcat, segments), [size(s, 1) for s in segments])
end

"""
    segment_ranges(T) -> Vector{UnitRange{Int}}

Row ranges of each segment in the concatenated data, e.g. `[1:100, 101:250]`
for `T = [100, 150]`.
"""
function segment_ranges(T::AbstractVector{<:Integer})
    segment_ends = cumsum(T)
    return [(segment_ends[i] - T[i] + 1):segment_ends[i] for i in eachindex(T)]
end

"""
    standardise_segments(X, T) -> Matrix

Z-score every channel of every segment separately (`options.standardise = 1`
in MATLAB). Channels with zero variance are only centred.
"""
function standardise_segments(X::AbstractMatrix, T)
    Y = copy(X)
    for segment in segment_ranges(T)
        values = view(Y, segment, :)
        channel_means = mean(values; dims = 1)
        channel_stds = std(values; dims = 1)
        channel_stds[channel_stds .== 0] .= 1
        values .= (values .- channel_means) ./ channel_stds
    end
    return Y
end

"""
    embeddata(X, T, lags) -> (embedded, embedded_T)

Time-delay embedding (embeddata.m / embedx.m). Each channel is repeated once
per lag: column `(channel - 1) * length(lags) + l` holds the channel shifted
by `lags[l]` (embedded[t] = X[t - lag]). Each segment loses
`max(lags) - min(lags)` samples (for lags that span zero), so the returned
segment lengths are `T .- span`.
"""
function embeddata(X::AbstractMatrix, T, lags::AbstractVector{<:Integer})
    n_lags = length(lags)
    lost_at_start = max(maximum(lags), 0)
    lost_at_end = max(-minimum(lags), 0)
    embedded_T = [t - lost_at_start - lost_at_end for t in T]
    all(>(1), embedded_T) || throw(ArgumentError(
        "segments must be longer than the embedding span " *
        "($(lost_at_start + lost_at_end) samples) plus one"))
    n_channels = size(X, 2)
    embedded = zeros(sum(embedded_T), n_channels * n_lags)
    rows_written = 0
    for segment in segment_ranges(T)
        values = view(X, segment, :)
        kept_times = (lost_at_start + 1):(length(segment) - lost_at_end)
        for channel in 1:n_channels, (l, lag) in enumerate(lags)
            column = (channel - 1) * n_lags + l
            for (i, t) in enumerate(kept_times)
                embedded[rows_written + i, column] = values[t - lag, channel]
            end
        end
        rows_written += length(kept_times)
    end
    return embedded, embedded_T
end

"""
    embedding_offsets(opts) -> (lost_at_start, lost_at_end)

Number of samples that time-delay embedding removes from the start and the
end of each segment (both 0 without embedding).
"""
function embedding_offsets(opts::HMMOptions)
    isembedded(opts) || return (0, 0)
    lags = opts.embeddedlags
    return (max(maximum(lags), 0), max(-minimum(lags), 0))
end

"""
    pca_loadings(X, n_components) -> (loadings, data_mean, explained)

Principal components of `X`. `n_components` is either a number of
components (1 or more) or a fraction of variance to keep (below 1).
Returns the loadings (one column per component, largest variance first),
the mean of the data, and the cumulative fraction of variance explained.
"""
function pca_loadings(X::AbstractMatrix, n_components::Real)
    data_mean = mean(X; dims = 1)
    covariance = Symmetric(cov(X .- data_mean; corrected = true))
    variances, directions = eigen(covariance)
    largest_first = sortperm(variances; rev = true)
    variances = variances[largest_first]
    directions = directions[:, largest_first]
    explained = cumsum(variances) ./ sum(variances)
    n_keep = n_components >= 1 ? Int(n_components) : findfirst(>=(n_components), explained)
    n_keep = min(n_keep, size(X, 2))
    return directions[:, 1:n_keep], vec(data_mean), explained
end

"""
    prepare_data(X, T, opts; A = nothing, Amean = nothing) -> (X, T, A, Amean)

The preprocessing of `hmmmar.m`, in the same order: standardise each
segment, time-delay embed, PCA, then standardise the principal components.
Pass the PCA loadings `A` and mean `Amean` of a trained model to reuse them
(e.g. when decoding new data); otherwise they are computed from `X`.
"""
function prepare_data(X::AbstractMatrix, T, opts::HMMOptions; A = nothing, Amean = nothing)
    data = opts.standardise ? standardise_segments(X, T) : Matrix{Float64}(X)
    segment_lengths = collect(Int, T)
    if isembedded(opts)
        data, segment_lengths = embeddata(data, segment_lengths, opts.embeddedlags)
    end
    if opts.pca > 0
        if A === nothing
            A, Amean, explained = pca_loadings(data, opts.pca)
            opts.verbose && println("Working in PCA space with $(size(A, 2)) components ",
                                    "(explained variance = $(explained[size(A, 2)]))")
        end
        data = (data .- transpose(Amean)) * A
        opts.standardise_pc && (data = standardise_segments(data, segment_lengths))
    end
    return data, segment_lengths, A, Amean
end
