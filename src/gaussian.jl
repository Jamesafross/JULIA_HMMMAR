# Gaussian observation model: priors, variational updates, expected
# log-likelihood and its KL terms. Mirrors obsinit.m, updateW.m,
# updateOmega.m and obslike.m of the MATLAB toolbox for order = 0.

"""
Default priors, as in `obsinit.m`/`rangeerror.m`: the prior on each state
mean is N(0, diag((range/2)²)); the precision prior has shape `ndim - 0.9`
and rate `diag(range)` (halved for the Gamma/diagonal case).
"""
function obs_priors(X::AbstractMatrix, opts::HMMOptions)
    ndim = size(X, 2)
    r = vec(maximum(X; dims = 1) .- minimum(X; dims = 1))
    r[r .== 0] .= 1.0
    prior_mean_mu = zeros(ndim)
    prior_mean_iS = 1 ./ (r ./ 2) .^ 2
    if isdiagcov(opts)
        prior_Omega = GammaPosterior(0.5 * (ndim + 0.1 - 1), 0.5 .* r)
    else
        prior_Omega = WishartPosterior(ndim + 0.1 - 1, Matrix(Diagonal(r)))
    end
    return prior_mean_mu, prior_mean_iS, prior_Omega
end

"""
    expected_loglik(X, hmm) -> (sum(T) × K) matrix

E_q[log N(xₜ | μₖ, Λₖ⁻¹)] for every time point and state, including the
uncertainty in the state mean (the trace term).
"""
function expected_loglik(X::AbstractMatrix, hmm::HMM)
    n, d = size(X)
    L = zeros(n, hmm.K)
    Z = Matrix{Float64}(undef, n, d)
    for k in 1:hmm.K
        prec = state_precision(hmm, k)
        Lam = expected_precision(prec)
        st = hmm.state[k]
        Z .= X .- transpose(st.mean_mu)
        const_k = -0.5 * d * log(2pi) + 0.5 * expected_logdet(prec) -
                  0.5 * tr(Lam * st.mean_S)
        # quad[t] = yₜ' Λ yₜ = ‖U yₜ‖² with Λ = U'U, using a triangular multiply
        U = cholesky(Symmetric(Lam, :U)).U
        rmul!(Z, transpose(U))
        Lk = view(L, :, k)
        fill!(Lk, 0.0)
        @inbounds for j in 1:d, t in 1:n
            Lk[t] += Z[t, j]^2
        end
        @inbounds for t in 1:n
            Lk[t] = const_k - 0.5 * Lk[t]
        end
    end
    return L
end

"""Update q(μₖ) given q(Λₖ) and the state probabilities (updateW.m)."""
function update_means!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix)
    hmm.train.zeromean && return hmm
    d = hmm.ndim
    for k in 1:hmm.K
        g = view(Gamma, :, k)
        Nk = sum(g)
        sx = transpose(X) * g
        Lam = expected_precision(state_precision(hmm, k))
        iS = Diagonal(hmm.prior_mean_iS) + Nk * Lam
        S = inv(Symmetric(Matrix(iS)))
        S = (S + S') / 2
        hmm.state[k].mean_S = S
        hmm.state[k].mean_mu = S * (Lam * sx + hmm.prior_mean_iS .* hmm.prior_mean_mu)
    end
    return hmm
end

# Expected weighted scatter Σₜ γₜ E[(xₜ - μ)(xₜ - μ)'] for state k.
function expected_scatter(hmm::HMM, X::AbstractMatrix, g::AbstractVector, k::Integer)
    st = hmm.state[k]
    # Σₜ γₜ yₜyₜ' = W'W with W = diag(√γ) Y, computed as a symmetric rank-k update
    W = (X .- transpose(st.mean_mu)) .* sqrt.(max.(g, 0.0))
    Sc = Matrix(Symmetric(BLAS.syrk('U', 'T', 1.0, W), :U))
    Sc .+= sum(g) .* st.mean_S
    return (Sc + Sc') / 2
end

"""Update q(Λ) given q(μ) and the state probabilities (updateOmega.m)."""
function update_precisions!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix)
    p0 = hmm.prior_Omega
    if isshared(hmm.train)
        Sc = sum(expected_scatter(hmm, X, view(Gamma, :, k), k) for k in 1:hmm.K)
        Ntot = sum(Gamma)
        hmm.Omega = precision_posterior(p0, Sc, Ntot)
    else
        for k in 1:hmm.K
            g = view(Gamma, :, k)
            Sc = expected_scatter(hmm, X, g, k)
            hmm.state[k].Omega = precision_posterior(p0, Sc, sum(g))
        end
    end
    return hmm
end

precision_posterior(p0::WishartPosterior, Sc, N) =
    WishartPosterior(p0.shape + N, Symmetric(p0.rate + Sc) |> Matrix)
precision_posterior(p0::GammaPosterior, Sc, N) =
    GammaPosterior(p0.shape + 0.5 * N, p0.rate .+ 0.5 .* diag(Sc))

"""Variational M-step for the observation model: means, then precisions."""
function obsupdate!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix)
    update_means!(hmm, X, Gamma)
    update_precisions!(hmm, X, Gamma)
    return hmm
end

"""
Initialise the observation model from state probabilities `Gamma` (e.g. a
random initial state time course): set the means to their weighted averages,
then run two rounds of the variational updates.
"""
function obsinit!(hmm::HMM, X::AbstractMatrix, Gamma::AbstractMatrix)
    d = hmm.ndim
    for k in 1:hmm.K
        g = view(Gamma, :, k)
        mu = hmm.train.zeromean ? zeros(d) : vec(transpose(X) * g) ./ max(sum(g), eps())
        hmm.state[k] = GaussianState(mu, zeros(d, d), nothing)
    end
    update_precisions!(hmm, X, Gamma)
    obsupdate!(hmm, X, Gamma)
    obsupdate!(hmm, X, Gamma)
    return hmm
end

"""Σ KL(q ‖ p) over the observation-model parameters."""
function obs_kl(hmm::HMM)
    s = 0.0
    if !hmm.train.zeromean
        for st in hmm.state
            s += gauss_kl_diagprior(st.mean_mu, st.mean_S, hmm.prior_mean_mu, hmm.prior_mean_iS)
        end
    end
    if isshared(hmm.train)
        s += kl(hmm.Omega, hmm.prior_Omega)
    else
        for st in hmm.state
            s += kl(st.Omega, hmm.prior_Omega)
        end
    end
    return s
end
