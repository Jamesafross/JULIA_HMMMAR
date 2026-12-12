# The model's types: distributions over a precision (inverse covariance)
# matrix, one state's Gaussian observation model, and the HMM itself.

"""A prior or posterior over a precision matrix (Wishart or Gamma)."""
abstract type PrecisionPosterior end

"""
Wishart distribution over a full precision matrix Λ, with the MATLAB
toolbox's `Gam_shape`/`Gam_rate` parameterisation: E[Λ] = shape * inv(rate).
"""
struct WishartPosterior <: PrecisionPosterior
    shape::Float64
    rate::Matrix{Float64}
end

"""
Independent Gamma distributions over the diagonal precisions λₙ:
E[λₙ] = shape / rate[n].
"""
struct GammaPosterior <: PrecisionPosterior
    shape::Float64
    rate::Vector{Float64}
end

"""Number of channels the precision matrix covers."""
ndims_prec(p::WishartPosterior) = size(p.rate, 1)
ndims_prec(p::GammaPosterior) = length(p.rate)

"""E[Λ], the expected precision matrix."""
expected_precision(p::WishartPosterior) = p.shape * inv(Symmetric(p.rate))
expected_precision(p::GammaPosterior) = Matrix(Diagonal(p.shape ./ p.rate))

"""E[log|Λ|], keeping all constants so that the free energy is exact."""
function expected_logdet(p::WishartPosterior)
    d = ndims_prec(p)
    return mvdigamma(p.shape / 2, d) + d * log(2) - logdet_pd(p.rate)
end
expected_logdet(p::GammaPosterior) = sum(digamma(p.shape) .- log.(p.rate))

"""KL(q ‖ p) between two precision distributions of the same kind."""
kl(q::WishartPosterior, p::WishartPosterior) = wishart_kl(q.shape, q.rate, p.shape, p.rate)
kl(q::GammaPosterior, p::GammaPosterior) =
    sum(gamma_kl(q.shape, q.rate[n], p.shape, p.rate[n]) for n in eachindex(q.rate))

"""
Posterior for one state's Gaussian observation model.

- `mean_mu`, `mean_S`: posterior mean and covariance of the state mean
  (`Mu_W`/`S_W` in MATLAB). Both are zero when `zeromean = true`.
- `Omega`: posterior over the state's precision matrix, or `nothing` when
  the covariance is shared across states (then it lives in `HMM.Omega`).
"""
mutable struct GaussianState
    mean_mu::Vector{Float64}
    mean_S::Matrix{Float64}
    Omega::Union{Nothing, PrecisionPosterior}
end

"""
A trained HMM. Field names follow the MATLAB `hmm` struct where possible.

- `P`, `Pi`: transition matrix and initial-state probabilities (posterior
  expectations under the variational distribution, normalised).
- `Dir2d_alpha`, `Dir_alpha`: posterior Dirichlet parameters of `P` and `Pi`.
- `prior_*`: the corresponding priors.
- `state[k]`: per-state observation model (`GaussianState`).
- `Omega`: shared precision posterior for `:sharedfull`/`:shareddiag`.
- `A`, `Amean`: PCA loadings and mean when `pca > 0` (`options.A` in MATLAB).
"""
mutable struct HMM
    K::Int
    ndim::Int
    train::HMMOptions
    prior_Dir2d_alpha::Matrix{Float64}
    prior_Dir_alpha::Vector{Float64}
    prior_mean_mu::Vector{Float64}
    prior_mean_iS::Vector{Float64}
    prior_Omega::PrecisionPosterior
    Dir2d_alpha::Matrix{Float64}
    Dir_alpha::Vector{Float64}
    P::Matrix{Float64}
    Pi::Vector{Float64}
    state::Vector{GaussianState}
    Omega::Union{Nothing, PrecisionPosterior}
    A::Union{Nothing, Matrix{Float64}}
    Amean::Union{Nothing, Vector{Float64}}
end

"""Short one-line description, e.g. `HMM(K = 3, ndim = 4, covtype = :full)`."""
function Base.show(io::IO, hmm::HMM)
    print(io, "HMM(K = $(hmm.K), ndim = $(hmm.ndim), covtype = :$(hmm.train.covtype)",
          hmm.train.zeromean ? ", zeromean" : "", ")")
end

"""Precision posterior used by state k (its own, or the shared one)."""
state_precision(hmm::HMM, k::Integer) =
    isshared(hmm.train) ? hmm.Omega : hmm.state[k].Omega
