# Scaled forward-backward and Viterbi for one segment.

"""
    forward_backward(logB, Pt, pit; keep_xi = false)

Forward-backward recursions for one segment.

- `logB`: (n × K) log observation likelihoods (here, expected under q(θ)).
- `Pt`: (K × K) transition weights, `pit`: initial-state weights. These need
  not be normalised: in variational Bayes they are exp(E[log P]) and
  exp(E[log Pi]).

Returns `(Gamma, Xisum, logZ, Xi)` where `Gamma` is (n × K) state
probabilities, `Xisum` the (K × K) expected transition counts, `logZ` the log
normaliser Σ_Z Π pit Pt B (the segment's contribution to the evidence lower
bound) and `Xi` the per-time joint probabilities ((n-1) × K × K) if
`keep_xi`, otherwise `nothing`.
"""
function forward_backward(logB::AbstractMatrix, Pt::AbstractMatrix, pit::AbstractVector;
                          keep_xi::Bool = false)
    n, K = size(logB)
    # Work in K × n layout (one column per time point) with scalar loops:
    # K is small, so BLAS calls and row views would dominate.
    c = vec(maximum(logB; dims = 2))
    B = Matrix{Float64}(undef, K, n)
    @inbounds for t in 1:n, k in 1:K
        B[k, t] = exp(logB[t, k] - c[t])
    end
    P = Matrix{Float64}(Pt)
    alpha = Matrix{Float64}(undef, K, n)
    scale = Vector{Float64}(undef, n)
    @inbounds begin
        s = 0.0
        for k in 1:K
            alpha[k, 1] = pit[k] * B[k, 1]
            s += alpha[k, 1]
        end
        scale[1] = s
        for k in 1:K
            alpha[k, 1] /= s
        end
        for t in 2:n
            s = 0.0
            for k in 1:K
                a = 0.0
                for j in 1:K
                    a += P[j, k] * alpha[j, t - 1]
                end
                a *= B[k, t]
                alpha[k, t] = a
                s += a
            end
            scale[t] = s
            inv_s = 1 / s
            for k in 1:K
                alpha[k, t] *= inv_s
            end
        end
    end
    beta = Matrix{Float64}(undef, K, n)
    tmp = Vector{Float64}(undef, K)
    Xisum = zeros(K, K)
    Xi = keep_xi ? zeros(n - 1, K, K) : nothing
    @inbounds begin
        for k in 1:K
            beta[k, n] = 1.0
        end
        for t in (n - 1):-1:1
            for k in 1:K
                tmp[k] = B[k, t + 1] * beta[k, t + 1]
            end
            inv_s = 1 / scale[t + 1]
            for j in 1:K
                b = 0.0
                for k in 1:K
                    b += P[j, k] * tmp[k]
                end
                beta[j, t] = b * inv_s
            end
            # joint probability of (state j at t, state k at t + 1)
            z = 0.0
            for k in 1:K, j in 1:K
                z += alpha[j, t] * tmp[k] * P[j, k]
            end
            inv_z = 1 / z
            for k in 1:K, j in 1:K
                xi = alpha[j, t] * tmp[k] * P[j, k] * inv_z
                Xisum[j, k] += xi
                keep_xi && (Xi[t, j, k] = xi)
            end
        end
    end
    Gamma = Matrix{Float64}(undef, n, K)
    @inbounds for t in 1:n
        s = 0.0
        for k in 1:K
            s += alpha[k, t] * beta[k, t]
        end
        inv_s = 1 / s
        for k in 1:K
            Gamma[t, k] = alpha[k, t] * beta[k, t] * inv_s
        end
    end
    logZ = sum(log, scale) + sum(c)
    return Gamma, Xisum, logZ, Xi
end

"""
    viterbi(logB, logP, logPi) -> Vector{Int}

Most probable state sequence for one segment.
"""
function viterbi(logB::AbstractMatrix, logP::AbstractMatrix, logPi::AbstractVector)
    n, K = size(logB)
    delta = zeros(n, K)
    psi = zeros(Int, n, K)
    delta[1, :] .= logPi .+ logB[1, :]
    for t in 2:n, k in 1:K
        best = -Inf; arg = 1
        for j in 1:K
            v = delta[t - 1, j] + logP[j, k]
            if v > best
                best = v; arg = j
            end
        end
        delta[t, k] = best + logB[t, k]
        psi[t, k] = arg
    end
    path = zeros(Int, n)
    path[n] = argmax(delta[n, :])
    for t in (n - 1):-1:1
        path[t] = psi[t + 1, path[t + 1]]
    end
    return path
end
