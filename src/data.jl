# Data handling. As in the MATLAB toolbox, data are a (sum(T) × ndim) matrix
# with a vector T of segment (session/trial) lengths. A vector of matrices,
# one per segment, is also accepted.

"""
    concatenate_data(X, T) -> (Xmat, T)

Return the data as one `Float64` matrix and a vector of segment lengths.
`X` may be a matrix (with `T` given, or omitted for one segment) or a vector
of matrices, one per segment (then `T` must be omitted).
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
    mats = [x isa AbstractVector ? reshape(x, :, 1) : x for x in X]
    return concatenate_data(reduce(vcat, mats), [size(m, 1) for m in mats])
end

"""Index ranges of each segment in the concatenated data."""
function segment_ranges(T::AbstractVector{<:Integer})
    ends = cumsum(T)
    return [(ends[i] - T[i] + 1):ends[i] for i in eachindex(T)]
end

"""Z-score each segment separately (as `options.standardise = 1` does)."""
function standardise_segments(X::AbstractMatrix, T)
    Y = copy(X)
    for r in segment_ranges(T)
        seg = view(Y, r, :)
        mu = mean(seg; dims = 1)
        sd = std(seg; dims = 1)
        sd[sd .== 0] .= 1
        seg .= (seg .- mu) ./ sd
    end
    return Y
end

"""
    embeddata(X, T, lags) -> (Xe, Te)

Time-delay embedding (embeddata.m/embedx.m). Column `(c-1)*L + l` holds
channel `c` shifted by `lags[l]` (Xe[t] = X[t - lag]). Each segment loses
`max(lags) - min(lags)` samples (for lags spanning zero), so `Te = T .- span`.
"""
function embeddata(X::AbstractMatrix, T, lags::AbstractVector{<:Integer})
    L = length(lags)
    lo = max(maximum(lags), 0)          # rows lost at the start
    hi = max(-minimum(lags), 0)         # rows lost at the end
    Te = [t - lo - hi for t in T]
    all(>(1), Te) || throw(ArgumentError(
        "segments must be longer than the embedding span ($(lo + hi) samples) plus one"))
    ndim = size(X, 2)
    Xe = zeros(sum(Te), ndim * L)
    out = 0
    for r in segment_ranges(T)
        seg = view(X, r, :)
        n = length(r)
        valid = (lo + 1):(n - hi)
        for c in 1:ndim, (l, lag) in enumerate(lags)
            col = (c - 1) * L + l
            for (i, t) in enumerate(valid)
                Xe[out + i, col] = seg[t - lag, c]
            end
        end
        out += length(valid)
    end
    return Xe, Te
end

"""Number of samples removed from the start and end of each segment."""
function embedding_offsets(opts::HMMOptions)
    isembedded(opts) || return (0, 0)
    lags = opts.embeddedlags
    return (max(maximum(lags), 0), max(-minimum(lags), 0))
end

"""
Principal components of the (embedded) data: returns the loadings `A`
(columns ordered by explained variance), the data mean, and the cumulative
explained-variance fractions.
"""
function pca_loadings(X::AbstractMatrix, ncomp::Real)
    mu = mean(X; dims = 1)
    C = Symmetric(cov(X .- mu; corrected = true))
    ev, V = eigen(C)
    order = sortperm(ev; rev = true)
    ev = ev[order]; V = V[:, order]
    explained = cumsum(ev) ./ sum(ev)
    p = ncomp >= 1 ? Int(ncomp) : findfirst(>=(ncomp), explained)
    p = min(p, size(X, 2))
    return V[:, 1:p], vec(mu), explained
end

"""
    prepare_data(X, T, opts; A = nothing, Amean = nothing)

The preprocessing pipeline of `hmmmar.m`, in the same order: standardise each
segment, time-delay embed, PCA (reusing `A`/`Amean` when given, e.g. when
decoding new data), then standardise the principal components.
Returns `(X, T, A, Amean)`.
"""
function prepare_data(X::AbstractMatrix, T, opts::HMMOptions; A = nothing, Amean = nothing)
    Xp = opts.standardise ? standardise_segments(X, T) : Matrix{Float64}(X)
    Tp = collect(Int, T)
    if isembedded(opts)
        Xp, Tp = embeddata(Xp, Tp, opts.embeddedlags)
    end
    if opts.pca > 0
        if A === nothing
            A, Amean, explained = pca_loadings(Xp, opts.pca)
            opts.verbose && println("Working in PCA space with $(size(A, 2)) components ",
                                    "(explained variance = $(explained[size(A, 2)]))")
        end
        Xp = (Xp .- transpose(Amean)) * A
        opts.standardise_pc && (Xp = standardise_segments(Xp, Tp))
    end
    return Xp, Tp, A, Amean
end
