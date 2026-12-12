# Special functions and the KL divergences between posteriors and priors
# that make up the free energy.

"""Log of the multivariate gamma function Γ_d(a)."""
function logmvgamma(a::Real, d::Integer)
    total = d * (d - 1) / 4 * log(pi)
    for j in 1:d
        total += loggamma(a + (1 - j) / 2)
    end
    return total
end

"""Multivariate digamma ψ_d(a) = Σ_j ψ(a + (1 - j)/2)."""
mvdigamma(a::Real, d::Integer) = sum(digamma(a + (1 - j) / 2) for j in 1:d)

"""log-determinant of a positive definite matrix, via its Cholesky factor."""
logdet_pd(A::AbstractMatrix) = logdet(cholesky(Symmetric(A)))

"""KL(Dir(a) ‖ Dir(b)). Entries where both are zero are ignored."""
function dirichlet_kl(a::AbstractVector, b::AbstractVector)
    used = (a .> 0) .| (b .> 0)
    a = a[used]
    b = b[used]
    sum_a = sum(a)
    sum_b = sum(b)
    kl = loggamma(sum_a) - sum(loggamma, a) - loggamma(sum_b) + sum(loggamma, b)
    kl += sum((a .- b) .* (digamma.(a) .- digamma(sum_a)))
    return kl
end

"""KL(Gamma(shape a, rate b) ‖ Gamma(shape a0, rate b0))."""
function gamma_kl(a::Real, b::Real, a0::Real, b0::Real)
    return (a - a0) * digamma(a) - loggamma(a) + loggamma(a0) +
           a0 * (log(b) - log(b0)) + a * (b0 - b) / b
end

"""
KL(N(m, S) ‖ N(m0, diag(1 ./ iS0))): the prior on a state mean has a
diagonal covariance, given here by its precisions `iS0`.
"""
function gauss_kl_diagprior(m::AbstractVector, S::AbstractMatrix,
                            m0::AbstractVector, iS0::AbstractVector)
    d = length(m)
    mean_difference = m .- m0
    return 0.5 * (sum(iS0 .* diag(S)) + sum(iS0 .* mean_difference .^ 2) - d -
                  sum(log, iS0) - logdet_pd(S))
end

"""
KL(W(shape ν, rate B) ‖ W(shape ν0, rate B0)) for Wishart distributions in
the toolbox's parameterisation: E[Λ] = ν B⁻¹ (i.e. scale matrix V = B⁻¹).
"""
function wishart_kl(nu::Real, B::AbstractMatrix, nu0::Real, B0::AbstractMatrix)
    d = size(B, 1)
    logdet_B = logdet_pd(B)
    logdet_B0 = logdet_pd(B0)
    trace_term = tr(B0 / Symmetric(B))
    return -0.5 * nu0 * (logdet_B0 - logdet_B) + 0.5 * nu * (trace_term - d) +
           logmvgamma(nu0 / 2, d) - logmvgamma(nu / 2, d) +
           0.5 * (nu - nu0) * mvdigamma(nu / 2, d)
end

"""Normalise each row of a matrix to sum to one (in place)."""
function normalise_rows!(A::AbstractMatrix)
    A ./= sum(A; dims = 2)
    return A
end
