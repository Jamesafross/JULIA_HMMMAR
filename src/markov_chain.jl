# The hidden Markov chain: Dirichlet priors and posteriors over the
# transition matrix P and the initial-state probabilities Pi.
# MATLAB equivalents: hmmhsinit.m and hsupdate.m.

"""
    hidden_priors(opts) -> (Dir2d_alpha, Dir_alpha)

Dirichlet prior parameters for the transition matrix (one row per state,
`DirichletDiag` on the diagonal and 1 elsewhere) and for the initial-state
probabilities (all 1), each scaled by its `PriorWeighting` option.
"""
function hidden_priors(opts::HMMOptions)
    n_states = opts.K
    transition_prior = ones(n_states, n_states)
    transition_prior[diagind(transition_prior)] .= opts.DirichletDiag
    transition_prior .*= opts.PriorWeightingP
    initial_prior = fill(opts.PriorWeightingPi, n_states)
    return transition_prior, initial_prior
end

"""
    expected_log_dirichlet_rows(alpha) -> Matrix

E[log p] for each row of Dirichlet parameters `alpha`:
ψ(alpha[j, k]) - ψ(Σₖ alpha[j, k]). Entries with `alpha = 0` give -Inf
(that transition is impossible).
"""
function expected_log_dirichlet_rows(alpha::AbstractMatrix)
    expected_log = similar(alpha)
    for row in axes(alpha, 1)
        digamma_of_row_sum = digamma(sum(view(alpha, row, :)))
        for col in axes(alpha, 2)
            a = alpha[row, col]
            expected_log[row, col] = a > 0 ? digamma(a) - digamma_of_row_sum : -Inf
        end
    end
    return expected_log
end

"""E[log p] for a single vector of Dirichlet parameters."""
expected_log_dirichlet(alpha::AbstractVector) =
    vec(expected_log_dirichlet_rows(reshape(alpha, 1, :)))

"""
    hsupdate!(hmm, Gamma, Xisum, T) -> hmm

Update q(P) and q(Pi): the posterior Dirichlet parameters are the priors
plus the expected transition counts `Xisum` (for P) and the state
probabilities at the first time point of each segment (for Pi).
"""
function hsupdate!(hmm::HMM, Gamma::AbstractMatrix, Xisum::AbstractMatrix, T)
    hmm.Dir2d_alpha = hmm.prior_Dir2d_alpha .+ Xisum
    hmm.Dir_alpha = copy(hmm.prior_Dir_alpha)
    for segment in segment_ranges(T)
        hmm.Dir_alpha .+= view(Gamma, first(segment), :)
    end
    refresh_PPi!(hmm)
    return hmm
end

"""
    refresh_PPi!(hmm) -> hmm

Recompute `hmm.P` and `hmm.Pi` from the posterior Dirichlet parameters, as
normalised exp(E[log ·]) (the same convention as hsupdate.m).
"""
function refresh_PPi!(hmm::HMM)
    hmm.P = normalise_rows!(exp.(expected_log_dirichlet_rows(hmm.Dir2d_alpha)))
    initial_probs = exp.(expected_log_dirichlet(hmm.Dir_alpha))
    hmm.Pi = initial_probs ./ sum(initial_probs)
    return hmm
end

"""
    approximate_Xisum(Gamma, T) -> Matrix

Approximate expected transition counts from the state probabilities alone,
Σₜ γₜ γₜ₊₁ᵀ within each segment (approximateXi.m). Used at initialisation,
before a forward-backward pass has given the exact counts.
"""
function approximate_Xisum(Gamma::AbstractMatrix, T)
    n_states = size(Gamma, 2)
    Xisum = zeros(n_states, n_states)
    for segment in segment_ranges(T)
        G = view(Gamma, segment, :)
        Xisum .+= transpose(G[1:(end - 1), :]) * G[2:end, :]
    end
    return Xisum
end

"""
    hidden_kl(hmm) -> Float64

KL divergence of the Markov chain posteriors from their priors: the initial
state Dirichlet plus one Dirichlet per row of the transition matrix.
"""
function hidden_kl(hmm::HMM)
    total = dirichlet_kl(hmm.Dir_alpha, hmm.prior_Dir_alpha)
    for row in 1:hmm.K
        total += dirichlet_kl(hmm.Dir2d_alpha[row, :], hmm.prior_Dir2d_alpha[row, :])
    end
    return total
end
