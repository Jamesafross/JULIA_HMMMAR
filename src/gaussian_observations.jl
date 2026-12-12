# The Gaussian observation model: each state has a mean and a precision
# (inverse covariance). This file has its priors, the expected
# log-likelihood of the data under each state, the variational updates of
# the means and precisions, and their KL terms in the free energy.
# MATLAB equivalents (order = 0): obsinit.m, updateW.m, updateOmega.m, obslike.m.

"""
Default priors, as in `obsinit.m`/`rangeerror.m`: the prior on each state
mean is N(0, diag((range/2)²)); the precision prior has shape `ndim - 0.9`
and rate `diag(range)` (halved for the Gamma/diagonal case).
"""
function obs_priors(X::AbstractMatrix, opts::HMMOptions)
    ndim = size(X, 2)
    data_range = vec(maximum(X; dims = 1) .- minimum(X; dims = 1))
    data_range[data_range .== 0] .= 1.0
    prior_mean_mu = zeros(ndim)
    prior_mean_iS = 1 ./ (data_range ./ 2) .^ 2
    if isdiagcov(opts)
        prior_Omega = GammaPosterior(0.5 * (ndim + 0.1 - 1), 0.5 .* data_range)
    else
        prior_Omega = WishartPosterior(ndim + 0.1 - 1, Matrix(Diagonal(data_range)))
    end
    return prior_mean_mu, prior_mean_iS, prior_Omega
end

"""
    expected_loglik(X, hmm; buffer) -> (sum(T) × K) matrix

E_q[log N(xₜ | μₖ, Λₖ⁻¹)] for every time point and state, including the
uncertainty in the state mean (the trace term). `buffer` is scratch space
the size of `X` (see [`scratch_buffer`](@ref)); pass one to avoid allocating
it on every call.
"""
function expected_loglik(X::AbstractMatrix, hmm::HMM; buffer::Matrix{Float64} = scratch_buffer(X))
    n, d = size(X)
    loglik = zeros(n, hmm.K)
    centred = buffer
    for k in 1:hmm.K
        precision = state_precision(hmm, k)
        Lam = expected_precision(precision)
        state = hmm.state[k]
        centred .= X .- transpose(state.mean_mu)
        constant = -0.5 * d * log(2pi) + 0.5 * expected_logdet(precision) -
                   0.5 * tr(Lam * state.mean_S)
        # The quadratic form yₜ' Λ yₜ = ‖U yₜ‖² with Λ = U'U, using a triangular multiply.
        U = cholesky(Symmetric(Lam, :U)).U
        rmul!(centred, transpose(U))
        state_loglik = view(loglik, :, k)
        fill!(state_loglik, 0.0)
        @inbounds for j in 1:d, t in 1:n
            state_loglik[t] += centred[t, j]^2
        end
        @inbounds for t in 1:n
            state_loglik[t] = constant - 0.5 * state_loglik[t]
        end
    end
    return loglik
end

"""Update q(μₖ) given q(Λₖ) and the state probabilities (updateW.m)."""
function update_means!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix)
    hmm.train.zeromean && return hmm
    for k in 1:hmm.K
        state_probs = view(Gamma, :, k)
        n_points = sum(state_probs)              # expected time points in state k
        weighted_sum = transpose(X) * state_probs
        Lam = expected_precision(state_precision(hmm, k))
        posterior_precision = Diagonal(hmm.prior_mean_iS) + n_points * Lam
        S = inv(Symmetric(Matrix(posterior_precision)))
        S = (S + S') / 2
        hmm.state[k].mean_S = S
        hmm.state[k].mean_mu = S * (Lam * weighted_sum + hmm.prior_mean_iS .* hmm.prior_mean_mu)
    end
    return hmm
end

"""
    scratch_buffer(X) -> Matrix{Float64}

Uninitialised scratch space the size of `X`. The training loop makes one
and reuses it in every cycle, so the large temporary matrices of the E- and
M-steps are not allocated (and garbage collected) again each time. This
does not change any result.
"""
scratch_buffer(X::AbstractMatrix) = Matrix{Float64}(undef, size(X))

"""
    expected_scatter(hmm, X, state_probs, k; buffer) -> Matrix

Expected weighted scatter Σₜ γₜ E[(xₜ - μₖ)(xₜ - μₖ)'] of the data around
state k's mean, where γₜ = `state_probs`. `buffer` is scratch space the size
of `X`.
"""
function expected_scatter(hmm::HMM, X::AbstractMatrix, state_probs::AbstractVector, k::Integer;
                          buffer::Matrix{Float64} = scratch_buffer(X))
    state = hmm.state[k]
    # Σₜ γₜ yₜyₜ' = W'W with W = diag(√γ) Y, computed as a symmetric rank-k update.
    W = buffer
    W .= (X .- transpose(state.mean_mu)) .* sqrt.(max.(state_probs, 0.0))
    scatter = Matrix(Symmetric(BLAS.syrk('U', 'T', 1.0, W), :U))
    scatter .+= sum(state_probs) .* state.mean_S   # uncertainty in the mean
    return (scatter + scatter') / 2
end

"""
Update q(Λ) given q(μ) and the state probabilities (updateOmega.m).
`buffer` is scratch space the size of `X`.
"""
function update_precisions!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix;
                            buffer::Matrix{Float64} = scratch_buffer(X))
    prior = hmm.prior_Omega
    if isshared(hmm.train)
        scatter = sum(expected_scatter(hmm, X, view(Gamma, :, k), k; buffer) for k in 1:hmm.K)
        hmm.Omega = precision_posterior(prior, scatter, sum(Gamma))
    else
        for k in 1:hmm.K
            state_probs = view(Gamma, :, k)
            scatter = expected_scatter(hmm, X, state_probs, k; buffer)
            hmm.state[k].Omega = precision_posterior(prior, scatter, sum(state_probs))
        end
    end
    return hmm
end

"""
    precision_posterior(prior, scatter, n_points) -> PrecisionPosterior

The conjugate update of a precision prior given the expected `scatter`
matrix of `n_points` (expected) data points.
"""
precision_posterior(prior::WishartPosterior, scatter, n_points) =
    WishartPosterior(prior.shape + n_points, Symmetric(prior.rate + scatter) |> Matrix)
precision_posterior(prior::GammaPosterior, scatter, n_points) =
    GammaPosterior(prior.shape + 0.5 * n_points, prior.rate .+ 0.5 .* diag(scatter))

"""
Variational M-step for the observation model: means, then precisions.
`buffer` is scratch space the size of `X`.
"""
function obsupdate!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix;
                    buffer::Matrix{Float64} = scratch_buffer(X))
    update_means!(hmm, X, Gamma)
    update_precisions!(hmm, X, Gamma; buffer)
    return hmm
end

"""
Initialise the observation model from state probabilities `Gamma` (e.g. a
random initial state time course): set the means to their weighted averages,
then run two rounds of the variational updates. `buffer` is scratch space
the size of `X`.
"""
function obsinit!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix;
                  buffer::Matrix{Float64} = scratch_buffer(X))
    d = hmm.ndim
    for k in 1:hmm.K
        state_probs = view(Gamma, :, k)
        weighted_mean = hmm.train.zeromean ? zeros(d) :
                        vec(transpose(X) * state_probs) ./ max(sum(state_probs), eps())
        hmm.state[k] = GaussianState(weighted_mean, zeros(d, d), nothing)
    end
    update_precisions!(hmm, X, Gamma; buffer)
    obsupdate!(hmm, X, Gamma; buffer)
    obsupdate!(hmm, X, Gamma; buffer)
    return hmm
end

"""Σ KL(q ‖ p) over the observation-model parameters."""
function obs_kl(hmm::HMM)
    total = 0.0
    if !hmm.train.zeromean
        for state in hmm.state
            total += gauss_kl_diagprior(state.mean_mu, state.mean_S, hmm.prior_mean_mu, hmm.prior_mean_iS)
        end
    end
    if isshared(hmm.train)
        total += kl(hmm.Omega, hmm.prior_Omega)
    else
        for state in hmm.state
            total += kl(state.Omega, hmm.prior_Omega)
        end
    end
    return total
end
