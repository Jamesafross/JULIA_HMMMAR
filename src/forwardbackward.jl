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
    c = vec(maximum(logB; dims = 2))
    B = exp.(logB .- c)
    alpha = zeros(n, K)
    scale = zeros(n)
    @views begin
        alpha[1, :] .= pit .* B[1, :]
        scale[1] = sum(alpha[1, :])
        alpha[1, :] ./= scale[1]
        PtT = transpose(Pt)
        for t in 2:n
            mul!(alpha[t, :], PtT, alpha[t - 1, :])
            alpha[t, :] .*= B[t, :]
            scale[t] = sum(alpha[t, :])
            alpha[t, :] ./= scale[t]
        end
        beta = ones(n, K)
        tmp = zeros(K)
        for t in (n - 1):-1:1
            tmp .= B[t + 1, :] .* beta[t + 1, :]
            mul!(beta[t, :], Pt, tmp)
            beta[t, :] ./= scale[t + 1]
        end
        Gamma = alpha .* beta
        Gamma ./= sum(Gamma; dims = 2)
        Xisum = zeros(K, K)
        Xi = keep_xi ? zeros(n - 1, K, K) : nothing
        xi = zeros(K, K)
        for t in 1:(n - 1)
            tmp .= B[t + 1, :] .* beta[t + 1, :]
            xi .= (alpha[t, :] * transpose(tmp)) .* Pt
            xi ./= sum(xi)
            Xisum .+= xi
            keep_xi && (Xi[t, :, :] .= xi)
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
