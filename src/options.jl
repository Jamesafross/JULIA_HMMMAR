# Training options (the `options` struct of the MATLAB toolbox) and the
# checks and data-dependent defaults applied to them (checkoptions.m).

"""Covariance types the Gaussian observation model supports."""
const COVTYPES = (:full, :diag, :sharedfull, :shareddiag)

"""
    HMMOptions(; K, kwargs...)

Training options. Names follow the MATLAB toolbox's `options` struct.

- `K`: number of states (required).
- `covtype`: `:full`, `:diag`, `:sharedfull` or `:shareddiag`. The default,
  `:auto`, picks `:full` for multichannel data and `:diag` for one channel,
  as the MATLAB toolbox does. `:uniquefull`/`:uniquediag` are accepted as
  aliases of the shared types.
- `zeromean`: if `true`, state means are fixed at zero and only the
  covariances differ between states. Defaults to `true` with time-delay
  embedding and `false` otherwise, as in MATLAB.
- `standardise`: z-score each segment (session/trial) before training.
- `embeddedlags`: lags for time-delay embedding, e.g. `-7:7` (TDE-HMM). Each
  segment loses `max(lags) - min(lags)` samples; use `padGamma` to restore
  the original length.
- `pca`: PCA after embedding. `0` for none, an integer for that many
  components, or a fraction in (0, 1) for that share of variance.
- `standardise_pc`: z-score each segment's principal components (defaults
  to `standardise`).
- `dropstates`: remove states that end up with (almost) no time points.
- `Fs`: sampling frequency, stored for the analysis functions.
- `cyc`: maximum number of variational cycles.
- `tol`: stop when the relative decrease of the free energy is below `tol`.
- `initrep`, `initcyc`: number of random initialisations, and the number of
  cycles each is run for before the best one (lowest free energy) is kept.
- `DirichletDiag`: prior weight on the diagonal of the transition matrix.
- `PriorWeightingP`, `PriorWeightingPi`: scale of the Dirichlet priors.
- `verbose`: print the free energy at every cycle.
- `rng`: random number generator used for initialisation.
"""
Base.@kwdef struct HMMOptions
    K::Int
    covtype::Symbol = :auto
    zeromean::Union{Nothing, Bool} = nothing
    standardise::Bool = true
    embeddedlags::Vector{Int} = [0]
    pca::Float64 = 0.0
    standardise_pc::Union{Nothing, Bool} = nothing
    dropstates::Bool = false
    Fs::Float64 = 1.0
    cyc::Int = 500
    tol::Float64 = 1e-5
    initrep::Int = 5
    initcyc::Int = 10
    DirichletDiag::Float64 = 10.0
    PriorWeightingP::Float64 = 1.0
    PriorWeightingPi::Float64 = 1.0
    verbose::Bool = false
    rng::AbstractRNG = Random.default_rng()
end

"""True when the options ask for time-delay embedding (more than one lag)."""
isembedded(opts::HMMOptions) = length(opts.embeddedlags) > 1

"""
    checkoptions(opts, ndim) -> HMMOptions

Fill in the defaults that depend on the data (`covtype = :auto`,
`zeromean`, `standardise_pc`), sort the lags, map the `:unique*` aliases to
the shared covariance types, and throw an `ArgumentError` for invalid or
contradictory settings. `ndim` is the number of channels.
"""
function checkoptions(opts::HMMOptions, ndim::Integer)
    opts.K >= 1 || throw(ArgumentError("K must be at least 1"))
    lags = sort(unique(opts.embeddedlags))
    embedded = length(lags) > 1
    covtype = opts.covtype
    covtype === :auto && (covtype = (ndim > 1 || embedded || opts.pca > 0) ? :full : :diag)
    if embedded && covtype !== :full
        throw(ArgumentError("with embeddedlags, covtype must be :full (as in HMM-MAR)"))
    end
    zeromean = opts.zeromean === nothing ? embedded : opts.zeromean
    standardise_pc = opts.standardise_pc === nothing ? opts.standardise : opts.standardise_pc
    opts.pca >= 0 || throw(ArgumentError("pca must be 0, a fraction in (0, 1) or a number of components"))
    opts.pca >= 1 && !isinteger(opts.pca) && throw(ArgumentError("pca above 1 must be a whole number of components"))
    covtype === :uniquefull && (covtype = :sharedfull)
    covtype === :uniquediag && (covtype = :shareddiag)
    covtype in COVTYPES ||
        throw(ArgumentError("covtype must be one of $(COVTYPES), got :$(opts.covtype)"))
    if covtype in (:sharedfull, :shareddiag) && zeromean && opts.K > 1
        throw(ArgumentError("with a shared covariance and zeromean = true all states are identical"))
    end
    opts.cyc >= 1 || throw(ArgumentError("cyc must be at least 1"))
    opts.DirichletDiag > 0 || throw(ArgumentError("DirichletDiag must be positive"))
    return HMMOptions(; K = opts.K, covtype, zeromean,
        standardise = opts.standardise, embeddedlags = lags, pca = opts.pca,
        standardise_pc, dropstates = opts.dropstates, Fs = opts.Fs,
        cyc = opts.cyc, tol = opts.tol,
        initrep = opts.initrep, initcyc = opts.initcyc,
        DirichletDiag = opts.DirichletDiag, PriorWeightingP = opts.PriorWeightingP,
        PriorWeightingPi = opts.PriorWeightingPi, verbose = opts.verbose, rng = opts.rng)
end

"""True when all states share one covariance matrix."""
isshared(opts::HMMOptions) = opts.covtype in (:sharedfull, :shareddiag)

"""True when the covariance is diagonal (independent channels)."""
isdiagcov(opts::HMMOptions) = opts.covtype in (:diag, :shareddiag)
