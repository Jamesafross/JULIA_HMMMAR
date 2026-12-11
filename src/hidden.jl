# The Markov chain: Dirichlet priors and posteriors over the transition
# matrix and initial-state probabilities (hmmhsinit.m, hsupdate.m).

function hidden_priors(opts::HMMOptions)
    K = opts.K
    Dir2d = ones(K, K)
    Dir2d[diagind(Dir2d)] .= opts.DirichletDiag
    Dir2d .*= opts.PriorWeightingP
    Dir = fill(opts.PriorWeightingPi, K)
    return Dir2d, Dir
end

# exp(E[log p]) for each row of Dirichlet parameters (unnormalised).
function expected_log_dirichlet_rows(A::AbstractMatrix)
    E = similar(A)
    for j in axes(A, 1)
        s = digamma(sum(view(A, j, :)))
        for k in axes(A, 2)
            E[j, k] = A[j, k] > 0 ? digamma(A[j, k]) - s : -Inf
        end
    end
    return E
end
expected_log_dirichlet(a::AbstractVector) = vec(expected_log_dirichlet_rows(reshape(a, 1, :)))

"""
Update q(P) and q(Pi) from the expected transition counts `Xisum` and the
state probabilities at the start of each segment.
"""
function hsupdate!(hmm::HMM, Gamma::AbstractMatrix, Xisum::AbstractMatrix, T)
    hmm.Dir2d_alpha = hmm.prior_Dir2d_alpha .+ Xisum
    hmm.Dir_alpha = copy(hmm.prior_Dir_alpha)
    for r in segment_ranges(T)
        hmm.Dir_alpha .+= view(Gamma, first(r), :)
    end
    refresh_PPi!(hmm)
    return hmm
end

# P and Pi reported as normalised exp(E[log ·]), as hsupdate.m does.
function refresh_PPi!(hmm::HMM)
    hmm.P = normalise_rows!(exp.(expected_log_dirichlet_rows(hmm.Dir2d_alpha)))
    pi_ = exp.(expected_log_dirichlet(hmm.Dir_alpha))
    hmm.Pi = pi_ ./ sum(pi_)
    return hmm
end

"""Approximate expected transition counts from Γ alone (approximateXi.m)."""
function approximate_Xisum(Gamma::AbstractMatrix, T)
    K = size(Gamma, 2)
    Xisum = zeros(K, K)
    for r in segment_ranges(T)
        G = view(Gamma, r, :)
        Xisum .+= transpose(G[1:(end - 1), :]) * G[2:end, :]
    end
    return Xisum
end

function hidden_kl(hmm::HMM)
    s = dirichlet_kl(hmm.Dir_alpha, hmm.prior_Dir_alpha)
    for j in 1:hmm.K
        s += dirichlet_kl(hmm.Dir2d_alpha[j, :], hmm.prior_Dir2d_alpha[j, :])
    end
    return s
end
