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
  covariances differ between states.
- `standardise`: z-score each segment (session/trial) before training.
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
    zeromean::Bool = false
    standardise::Bool = true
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

"""Resolve `:auto` and alias covariance types, and validate options."""
function checkoptions(opts::HMMOptions, ndim::Integer)
    opts.K >= 1 || throw(ArgumentError("K must be at least 1"))
    covtype = opts.covtype
    covtype === :auto && (covtype = ndim > 1 ? :full : :diag)
    covtype === :uniquefull && (covtype = :sharedfull)
    covtype === :uniquediag && (covtype = :shareddiag)
    covtype in COVTYPES ||
        throw(ArgumentError("covtype must be one of $(COVTYPES), got :$(opts.covtype)"))
    if covtype in (:sharedfull, :shareddiag) && opts.zeromean && opts.K > 1
        throw(ArgumentError("with a shared covariance and zeromean = true all states are identical"))
    end
    opts.cyc >= 1 || throw(ArgumentError("cyc must be at least 1"))
    opts.DirichletDiag > 0 || throw(ArgumentError("DirichletDiag must be positive"))
    return HMMOptions(; K = opts.K, covtype, zeromean = opts.zeromean,
        standardise = opts.standardise, cyc = opts.cyc, tol = opts.tol,
        initrep = opts.initrep, initcyc = opts.initcyc,
        DirichletDiag = opts.DirichletDiag, PriorWeightingP = opts.PriorWeightingP,
        PriorWeightingPi = opts.PriorWeightingPi, verbose = opts.verbose, rng = opts.rng)
end

isshared(opts::HMMOptions) = opts.covtype in (:sharedfull, :shareddiag)
isdiagcov(opts::HMMOptions) = opts.covtype in (:diag, :shareddiag)
