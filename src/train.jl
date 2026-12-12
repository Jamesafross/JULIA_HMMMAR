# Training: the variational Bayes loop, its E-step and free energy, random
# initialisation, dropping empty states, and the `hmmmar` entry point.
# MATLAB equivalents: hmmmar.m, hmmtrain.m, hsinference.m, hmmmar_init.m,
# initGamma_random.m, getactivestates.m, evalfreeenergy.m, hmmfe.m.

"""Create an HMM with priors set from the data and posteriors set to priors."""
function new_hmm(X::AbstractMatrix, opts::HMMOptions)
    d = size(X, 2)
    K = opts.K
    prior_mean_mu, prior_mean_iS, prior_Omega = obs_priors(X, opts)
    transition_prior, initial_prior = hidden_priors(opts)
    states = [GaussianState(zeros(d), zeros(d, d), nothing) for _ in 1:K]
    hmm = HMM(K, d, opts, transition_prior, initial_prior,
              prior_mean_mu, prior_mean_iS, prior_Omega,
              copy(transition_prior), copy(initial_prior), zeros(K, K), zeros(K), states,
              nothing, nothing, nothing)
    refresh_PPi!(hmm)
    return hmm
end

"""
    hsinference(X, T, hmm; keep_xi = false, buffer)

Variational E-step (hsinference.m): forward-backward on every segment with
expected log-likelihoods and exp(E[log P]), exp(E[log Pi]).
Returns `(Gamma, Xisum, logZ, Xi)` with `logZ` summed over segments.
`buffer` is scratch space the size of `X` (see [`scratch_buffer`](@ref)).
"""
function hsinference(X::AbstractMatrix, T, hmm::HMM; keep_xi::Bool = false,
                     buffer::Matrix{Float64} = scratch_buffer(X))
    loglik = expected_loglik(X, hmm; buffer)
    transition_weights = exp.(expected_log_dirichlet_rows(hmm.Dir2d_alpha))
    initial_weights = exp.(expected_log_dirichlet(hmm.Dir_alpha))
    K = hmm.K
    Gamma = zeros(size(X, 1), K)
    Xisum = zeros(K, K)
    segment_Xis = keep_xi ? Array{Float64, 3}[] : nothing
    logZ = 0.0
    work = ForwardBackwardWork(maximum(T), K)   # reused by every segment
    for segment in segment_ranges(T)
        _, segment_Xisum, segment_logZ, segment_Xi =
            forward_backward(view(loglik, segment, :), transition_weights, initial_weights;
                             keep_xi, Gamma = view(Gamma, segment, :), work)
        Xisum .+= segment_Xisum
        logZ += segment_logZ
        keep_xi && push!(segment_Xis, segment_Xi)
    end
    Xi = keep_xi ? reduce(vcat, segment_Xis) : nothing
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
    data, segment_lengths = concatenate_data(X, T)
    data, segment_lengths = prepare_data(data, segment_lengths, hmm.train;
                                         A = hmm.A, Amean = hmm.Amean)
    _, _, logZ, _ = hsinference(data, segment_lengths, hmm)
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
    cumulative_P = cumsum(P; dims = 2)
    Gamma = zeros(sum(T), K)
    for segment in segment_ranges(T)
        state = rand(rng, 1:K)
        for t in segment
            if t > first(segment)
                state = min(searchsortedfirst(view(cumulative_P, state, :), rand(rng)), K)
            end
            Gamma[t, state] = 1.0
        end
        # A little noise so that no state probability is exactly zero.
        segment_Gamma = view(Gamma, segment, :)
        segment_Gamma .+= 1e-4 .* rand(rng, length(segment), K)
        normalise_rows!(segment_Gamma)
    end
    return Gamma
end

"""
Initialise all posteriors from a state time course `Gamma`. `buffer` is
scratch space the size of `X`.
"""
function hmm_from_gamma(X::AbstractMatrix, T, opts::HMMOptions, Gamma::AbstractMatrix;
                        buffer::Matrix{Float64} = scratch_buffer(X))
    hmm = new_hmm(X, opts)
    obsinit!(hmm, X, Gamma; buffer)
    hsupdate!(hmm, Gamma, approximate_Xisum(Gamma, T), T)
    return hmm
end

"""
A state is dropped when its expected number of time points Σₜ Γₜₖ is at
most this (getactivestates.m: max(4·order·ndim + 5, 10), which is 10 for
the Gaussian model).
"""
const DROPSTATE_THRESHOLD = 10.0

"""Keep only the states marked in `active` (getactivestates.m with dropstates)."""
function dropstates!(hmm::HMM, active::AbstractVector{Bool})
    kept = findall(active)
    isempty(kept) && error("all states would be dropped")
    hmm.K = length(kept)
    hmm.state = hmm.state[kept]
    hmm.prior_Dir2d_alpha = hmm.prior_Dir2d_alpha[kept, kept]
    hmm.prior_Dir_alpha = hmm.prior_Dir_alpha[kept]
    hmm.Dir2d_alpha = hmm.Dir2d_alpha[kept, kept]
    hmm.Dir_alpha = hmm.Dir_alpha[kept]
    refresh_PPi!(hmm)
    return hmm
end

"""
    hmmtrain!(hmm, X, T; cyc, tol, verbose, buffer) -> (Gamma, Xisum, fehist)

Run variational cycles from the current posteriors. Each cycle: E-step,
free energy, convergence check, then M-step (observation model and Markov
chain). Stops when the relative change in free energy falls below `tol`.
The returned `Gamma` always corresponds to the returned posteriors.
`buffer` is scratch space the size of `X`, reused by every cycle.
"""
function hmmtrain!(hmm::HMM, X::AbstractMatrix, T; cyc::Integer = hmm.train.cyc,
                   tol::Real = hmm.train.tol, verbose::Bool = hmm.train.verbose,
                   buffer::Matrix{Float64} = scratch_buffer(X))
    fehist = Float64[]
    Gamma = Xisum = nothing
    for cycle in 1:cyc
        Gamma, Xisum, logZ, _ = hsinference(X, T, hmm; buffer)
        if hmm.train.dropstates && hmm.K > 1
            active = vec(sum(Gamma; dims = 1)) .> DROPSTATE_THRESHOLD
            if !all(active)
                verbose && println("cycle $cycle: dropping state(s) $(findall(.!active)), ",
                                   "$(count(active)) left")
                dropstates!(hmm, active)
                Gamma, Xisum, logZ, _ = hsinference(X, T, hmm; buffer)
                # The free energy is not comparable across a change of K.
                empty!(fehist)
            end
        end
        push!(fehist, freeenergy(hmm, logZ))
        if length(fehist) > 1
            relative_change = (fehist[end] - fehist[end - 1]) / abs(fehist[1] - fehist[end])
            verbose && println("cycle $cycle free energy = $(fehist[end]), relative change = $relative_change")
            abs(relative_change) < tol && break
        else
            verbose && println("cycle $cycle free energy = $(fehist[end])")
        end
        obsupdate!(hmm, X, Gamma; buffer)
        hsupdate!(hmm, Gamma, Xisum, T)
        if cycle == cyc
            Gamma, Xisum, logZ, _ = hsinference(X, T, hmm; buffer)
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
    data, segment_lengths = concatenate_data(X, T)
    opts = checkoptions(options, size(data, 2))
    data, segment_lengths, A, Amean = prepare_data(data, segment_lengths, opts)
    rng = opts.rng
    buffer = scratch_buffer(data)   # shared by every training cycle below

    # As hmmmar_init.m: the random initial state time courses are made
    # sticky in proportion to the segment length, not with DirichletDiag.
    init_stickiness = min(median(segment_lengths) / 10, 500)
    random_start() = hmm_from_gamma(data, segment_lengths, opts,
                                    initGamma_random(segment_lengths, opts.K, init_stickiness; rng);
                                    buffer)
    if opts.initrep > 0 && opts.initcyc > 0 && opts.K > 1
        # Several short runs from random starts; keep the one with the lowest free energy.
        hmm = nothing
        best_free_energy = Inf
        for rep in 1:opts.initrep
            candidate = random_start()
            _, _, fe = hmmtrain!(candidate, data, segment_lengths; cyc = opts.initcyc,
                                 verbose = false, buffer)
            opts.verbose && println("init rep $rep free energy = $(fe[end])")
            if fe[end] < best_free_energy
                hmm, best_free_energy = candidate, fe[end]
            end
        end
    else
        hmm = random_start()
    end
    hmm.A = A
    hmm.Amean = Amean
    _, _, fehist = hmmtrain!(hmm, data, segment_lengths; buffer)
    Gamma, _, _, Xi = hsinference(data, segment_lengths, hmm; keep_xi = true, buffer)
    vpath = decode_viterbi(data, segment_lengths, hmm)
    return hmm, Gamma, Xi, vpath, fehist
end
hmmmar(X, T = nothing; kwargs...) = hmmmar(X, T, HMMOptions(; kwargs...))
