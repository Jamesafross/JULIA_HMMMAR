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
