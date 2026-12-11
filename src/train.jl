# Variational Bayes training loop (hmmtrain.m), initialisation
# (hmmmar_init.m, initGamma_random.m) and the hmmmar entry point.

"""Create an HMM with priors set from the data and posteriors set to priors."""
function new_hmm(X::AbstractMatrix, opts::HMMOptions)
    d = size(X, 2)
    K = opts.K
    mu0, iS0, Om0 = obs_priors(X, opts)
    Dir2d, Dir = hidden_priors(opts)
    states = [GaussianState(zeros(d), zeros(d, d), nothing) for _ in 1:K]
    hmm = HMM(K, d, opts, Dir2d, Dir, mu0, iS0, Om0,
              copy(Dir2d), copy(Dir), zeros(K, K), zeros(K), states, nothing,
              nothing, nothing)
    refresh_PPi!(hmm)
    return hmm
end

"""
    hsinference(X, T, hmm; keep_xi = false)

Variational E-step (hsinference.m): forward-backward on every segment with
expected log-likelihoods and exp(E[log P]), exp(E[log Pi]).
Returns `(Gamma, Xisum, logZ, Xi)` with `logZ` summed over segments.
"""
function hsinference(X::AbstractMatrix, T, hmm::HMM; keep_xi::Bool = false)
    L = expected_loglik(X, hmm)
    Pt = exp.(expected_log_dirichlet_rows(hmm.Dir2d_alpha))
    pit = exp.(expected_log_dirichlet(hmm.Dir_alpha))
    K = hmm.K
    Gamma = zeros(size(X, 1), K)
    Xisum = zeros(K, K)
    Xis = keep_xi ? Array{Float64, 3}[] : nothing
    logZ = 0.0
    for r in segment_ranges(T)
        G, Xs, lz, Xi = forward_backward(view(L, r, :), Pt, pit; keep_xi)
        Gamma[r, :] .= G
        Xisum .+= Xs
        logZ += lz
        keep_xi && push!(Xis, Xi)
    end
    Xi = keep_xi ? reduce(vcat, Xis) : nothing
    return Gamma, Xisum, logZ, Xi
end

"""
Variational free energy (the negative evidence lower bound) given the log
normaliser from the E-step that used the current posteriors. Lower is better.
"""
freeenergy(hmm::HMM, logZ::Real) = -logZ + obs_kl(hmm) + hidden_kl(hmm)

"""
    hmmfe(X, T, hmm) -> Float64

Free energy of a trained model on (possibly new) data, as `hmmfe.m`.
The data are standardised if the model was trained with `standardise`.
"""
function hmmfe(X, T, hmm::HMM)
    Xm, Tv = concatenate_data(X, T)
    Xm, Tv = prepare_data(Xm, Tv, hmm.train; A = hmm.A, Amean = hmm.Amean)
    _, _, logZ, _ = hsinference(Xm, Tv, hmm)
    return freeenergy(hmm, logZ)
end
hmmfe(X, hmm::HMM) = hmmfe(X, nothing, hmm)

"""
    initGamma_random(T, K, DirichletDiag; rng) -> Matrix

Random state time course drawn from a Markov chain whose transition matrix
has `DirichletDiag` on the diagonal and ones elsewhere (row-normalised), as
`initGamma_random.m`.
"""
function initGamma_random(T, K::Integer, DirichletDiag::Real;
                          rng::AbstractRNG = Random.default_rng())
    P = ones(K, K) .+ (DirichletDiag - 1) .* Matrix(I, K, K)
    normalise_rows!(P)
    cP = cumsum(P; dims = 2)
    Gamma = zeros(sum(T), K)
    for r in segment_ranges(T)
        s = rand(rng, 1:K)
        for t in r
            t > first(r) && (s = min(searchsortedfirst(view(cP, s, :), rand(rng)), K))
            Gamma[t, s] = 1.0
        end
        G = view(Gamma, r, :)
        G .+= 1e-4 .* rand(rng, length(r), K)
        normalise_rows!(G)
    end
    return Gamma
end

"""Initialise all posteriors from a state time course `Gamma`."""
function hmm_from_gamma(X::AbstractMatrix, T, opts::HMMOptions, Gamma::AbstractMatrix)
    hmm = new_hmm(X, opts)
    obsinit!(hmm, X, Gamma)
    hsupdate!(hmm, Gamma, approximate_Xisum(Gamma, T), T)
    return hmm
end

# getactivestates.m: a state is dropped when Σₜ Γₜₖ ≤ max(4·order·ndim + 5, 10),
# which is 10 for the Gaussian model.
const DROPSTATE_THRESHOLD = 10.0

"""Keep only the states marked in `active` (getactivestates.m with dropstates)."""
function dropstates!(hmm::HMM, active::AbstractVector{Bool})
    idx = findall(active)
    isempty(idx) && error("all states would be dropped")
    hmm.K = length(idx)
    hmm.state = hmm.state[idx]
    hmm.prior_Dir2d_alpha = hmm.prior_Dir2d_alpha[idx, idx]
    hmm.prior_Dir_alpha = hmm.prior_Dir_alpha[idx]
    hmm.Dir2d_alpha = hmm.Dir2d_alpha[idx, idx]
    hmm.Dir_alpha = hmm.Dir_alpha[idx]
    refresh_PPi!(hmm)
    return hmm
end

"""
    hmmtrain!(hmm, X, T; cyc, tol, verbose) -> (Gamma, Xisum, fehist)

Run variational cycles from the current posteriors. Each cycle: E-step,
free energy, convergence check, then M-step (observation model and Markov
chain). Stops when the relative change in free energy falls below `tol`.
The returned `Gamma` always corresponds to the returned posteriors.
"""
function hmmtrain!(hmm::HMM, X::AbstractMatrix, T; cyc::Integer = hmm.train.cyc,
                   tol::Real = hmm.train.tol, verbose::Bool = hmm.train.verbose)
    fehist = Float64[]
    Gamma = Xisum = nothing
    for cycle in 1:cyc
        Gamma, Xisum, logZ, _ = hsinference(X, T, hmm)
        if hmm.train.dropstates && hmm.K > 1
            active = vec(sum(Gamma; dims = 1)) .> DROPSTATE_THRESHOLD
            if !all(active)
                verbose && println("cycle $cycle: dropping state(s) $(findall(.!active)), ",
                                   "$(count(active)) left")
                dropstates!(hmm, active)
                Gamma, Xisum, logZ, _ = hsinference(X, T, hmm)
                # The free energy is not comparable across a change of K.
                empty!(fehist)
            end
        end
        push!(fehist, freeenergy(hmm, logZ))
        if length(fehist) > 1
            chg = (fehist[end] - fehist[end - 1]) / abs(fehist[1] - fehist[end])
            verbose && println("cycle $cycle free energy = $(fehist[end]), relative change = $chg")
            abs(chg) < tol && break
        else
            verbose && println("cycle $cycle free energy = $(fehist[end])")
        end
        obsupdate!(hmm, X, Gamma)
        hsupdate!(hmm, Gamma, Xisum, T)
        if cycle == cyc
            Gamma, Xisum, logZ, _ = hsinference(X, T, hmm)
            push!(fehist, freeenergy(hmm, logZ))
        end
    end
    return Gamma, Xisum, fehist
end

"""
    hmmmar(X, T; K, kwargs...) -> (hmm, Gamma, Xi, vpath, fehist)
    hmmmar(X, T, options::HMMOptions)

Train an HMM with Gaussian states by variational Bayes, as `hmmmar.m`.

- `X`: (sum(T) × ndim) data matrix, or a vector of matrices (one per
  segment; pass `T = nothing`).
- `T`: vector of segment lengths (sessions or trials).
- keyword arguments: see [`HMMOptions`](@ref).

Returns the trained `hmm`, the state probabilities `Gamma` (sum(T) × K),
the joint probabilities of consecutive states `Xi` ((sum(T) - N) × K × K),
the Viterbi path `vpath` and the free-energy history `fehist`.

With `embeddedlags`, each segment of `Gamma`/`vpath` is shorter by the
embedding span, as in MATLAB; `padGamma(Gamma, T, hmm)` restores the length.
With `dropstates = true`, `hmm.K` (and the columns of `Gamma`) can end up
smaller than `K`.
"""
function hmmmar(X, T, options::HMMOptions)
    Xm, Tv = concatenate_data(X, T)
    opts = checkoptions(options, size(Xm, 2))
    Xm, Tv, A, Amean = prepare_data(Xm, Tv, opts)
    rng = opts.rng

    best = nothing; bestfe = Inf
    # As hmmmar_init.m: the random initial state time courses are made
    # sticky in proportion to the segment length, not with DirichletDiag.
    Dinit = min(median(Tv) / 10, 500)
    if opts.initrep > 0 && opts.initcyc > 0 && opts.K > 1
        for rep in 1:opts.initrep
            G0 = initGamma_random(Tv, opts.K, Dinit; rng)
            h = hmm_from_gamma(Xm, Tv, opts, G0)
            _, _, fe = hmmtrain!(h, Xm, Tv; cyc = opts.initcyc, verbose = false)
            opts.verbose && println("init rep $rep free energy = $(fe[end])")
            if fe[end] < bestfe
                best, bestfe = h, fe[end]
            end
        end
    else
        G0 = initGamma_random(Tv, opts.K, Dinit; rng)
        best = hmm_from_gamma(Xm, Tv, opts, G0)
    end
    hmm = best
    hmm.A = A; hmm.Amean = Amean
    _, _, fehist = hmmtrain!(hmm, Xm, Tv)
    Gamma, _, _, Xi = hsinference(Xm, Tv, hmm; keep_xi = true)
    vpath = decode_viterbi(Xm, Tv, hmm)
    return hmm, Gamma, Xi, vpath, fehist
end
hmmmar(X, T = nothing; kwargs...) = hmmmar(X, T, HMMOptions(; kwargs...))
