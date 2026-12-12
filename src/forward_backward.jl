# Inference of the hidden states for one segment, given the log observation
# likelihoods: the scaled forward-backward recursions (state probabilities)
# and the Viterbi algorithm (most probable state sequence).

"""
    ForwardBackwardWork(max_length, K)

Scratch arrays for [`forward_backward`](@ref), big enough for segments of up
to `max_length` time points. The E-step makes one and reuses it for every
segment, instead of allocating these arrays again for each segment.
"""
struct ForwardBackwardWork
    likelihood::Matrix{Float64}   # K × n
    alpha::Matrix{Float64}        # K × n
    beta::Matrix{Float64}         # K × n
    log_scale::Vector{Float64}
    normaliser::Vector{Float64}
    next_term::Vector{Float64}    # K
end
ForwardBackwardWork(max_length::Integer, K::Integer) =
    ForwardBackwardWork(Matrix{Float64}(undef, K, max_length), Matrix{Float64}(undef, K, max_length),
                        Matrix{Float64}(undef, K, max_length), Vector{Float64}(undef, max_length),
                        Vector{Float64}(undef, max_length), Vector{Float64}(undef, K))

"""
    forward_backward(logB, Pt, pit; keep_xi = false, Gamma, work) -> (Gamma, Xisum, logZ, Xi)

Forward-backward recursions for one segment of `n` time points and `K`
states.

- `logB`: (n × K) log observation likelihoods (in variational Bayes, their
  expectation under q(θ)).
- `Pt`: (K × K) transition weights and `pit`: initial-state weights. They
  need not be normalised: in variational Bayes they are exp(E[log P]) and
  exp(E[log Pi]).
- `Gamma`: optional (n × K) array to write the state probabilities into
  (e.g. a view of the full Γ), and `work`: optional
  [`ForwardBackwardWork`](@ref) scratch arrays. Both only save allocations.

Returns
- `Gamma`: (n × K) state probabilities,
- `Xisum`: (K × K) expected number of transitions from each state to each,
- `logZ`: log of the normaliser Σ_Z Π pit Pt B (this segment's contribution
  to the evidence lower bound),
- `Xi`: ((n-1) × K × K) joint probabilities of consecutive states if
  `keep_xi`, otherwise `nothing`.
"""
function forward_backward(logB::AbstractMatrix, Pt::AbstractMatrix, pit::AbstractVector;
                          keep_xi::Bool = false,
                          Gamma::AbstractMatrix = Matrix{Float64}(undef, size(logB)),
                          work::ForwardBackwardWork = ForwardBackwardWork(size(logB)...))
    n, K = size(logB)
    # Arrays are K × n (one column per time point) and the loops are written
    # out by hand: K is small, so BLAS calls and row views would dominate.

    # Likelihoods, scaled per time point by their largest value to avoid
    # underflow; the scale is added back into logZ at the end.
    log_scale = view(work.log_scale, 1:n)
    likelihood = view(work.likelihood, :, 1:n)
    @inbounds for t in 1:n
        largest = -Inf
        for k in 1:K
            largest = max(largest, logB[t, k])
        end
        log_scale[t] = largest
        for k in 1:K
            likelihood[k, t] = exp(logB[t, k] - largest)
        end
    end
    P = Matrix{Float64}(Pt)

    # Forward pass: alpha[:, t] = p(state at t | data up to t), and
    # normaliser[t] = p(data at t | data before t) (up to the scaling above).
    alpha = view(work.alpha, :, 1:n)
    normaliser = view(work.normaliser, 1:n)
    @inbounds begin
        total = 0.0
        for k in 1:K
            alpha[k, 1] = pit[k] * likelihood[k, 1]
            total += alpha[k, 1]
        end
        normaliser[1] = total
        for k in 1:K
            alpha[k, 1] /= total
        end
        for t in 2:n
            total = 0.0
            for k in 1:K
                predicted = 0.0
                for j in 1:K
                    predicted += P[j, k] * alpha[j, t - 1]
                end
                alpha[k, t] = predicted * likelihood[k, t]
                total += alpha[k, t]
            end
            normaliser[t] = total
            for k in 1:K
                alpha[k, t] /= total
            end
        end
    end

    # Backward pass, accumulating the expected transition counts as we go.
    beta = view(work.beta, :, 1:n)
    next_term = work.next_term   # likelihood × beta at t + 1
    Xisum = zeros(K, K)
    Xi = keep_xi ? zeros(n - 1, K, K) : nothing
    @inbounds begin
        for k in 1:K
            beta[k, n] = 1.0
        end
        for t in (n - 1):-1:1
            for k in 1:K
                next_term[k] = likelihood[k, t + 1] * beta[k, t + 1]
            end
            for j in 1:K
                total = 0.0
                for k in 1:K
                    total += P[j, k] * next_term[k]
                end
                beta[j, t] = total / normaliser[t + 1]
            end
            # Joint probability of (state j at t, state k at t + 1).
            joint_total = 0.0
            for k in 1:K, j in 1:K
                joint_total += alpha[j, t] * next_term[k] * P[j, k]
            end
            for k in 1:K, j in 1:K
                joint = alpha[j, t] * next_term[k] * P[j, k] / joint_total
                Xisum[j, k] += joint
                keep_xi && (Xi[t, j, k] = joint)
            end
        end
    end

    # State probabilities: alpha × beta, normalised at each time point.
    @inbounds for t in 1:n
        total = 0.0
        for k in 1:K
            total += alpha[k, t] * beta[k, t]
        end
        for k in 1:K
            Gamma[t, k] = alpha[k, t] * beta[k, t] / total
        end
    end
    logZ = sum(log, normaliser) + sum(log_scale)
    return Gamma, Xisum, logZ, Xi
end

"""
    viterbi(logB, logP, logPi) -> Vector{Int}

Most probable state sequence for one segment, given the (n × K) log
likelihoods, the log transition matrix and the log initial-state
probabilities.
"""
function viterbi(logB::AbstractMatrix, logP::AbstractMatrix, logPi::AbstractVector)
    n, K = size(logB)
    best_log_prob = zeros(n, K)     # best path ending in state k at time t
    best_previous = zeros(Int, n, K) # the state before it on that path
    best_log_prob[1, :] .= logPi .+ logB[1, :]
    for t in 2:n, k in 1:K
        best_value = -Inf
        best_state = 1
        for j in 1:K
            value = best_log_prob[t - 1, j] + logP[j, k]
            if value > best_value
                best_value = value
                best_state = j
            end
        end
        best_log_prob[t, k] = best_value + logB[t, k]
        best_previous[t, k] = best_state
    end
    path = zeros(Int, n)
    path[n] = argmax(best_log_prob[n, :])
    for t in (n - 1):-1:1
        path[t] = best_previous[t + 1, path[t + 1]]
    end
    return path
end
