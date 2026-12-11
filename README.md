# HMMMAR.jl

A Julia port of the OHBA [HMM-MAR](https://github.com/OHBA-analysis/HMM-MAR)
MATLAB toolbox: hidden Markov models estimated by variational Bayes.

**Status: milestone 1 (Gaussian HMM).** The Gaussian observation model
(`order = 0` in the MATLAB toolbox) works, with all four covariance types.
MAR observation models, time-delay embedding and spectra are planned next
(see the roadmap below).

## Quick start

```julia
using HMMMAR

# X: (sum(T) × channels) data, T: lengths of each session/trial
hmm, Gamma, Xi, vpath, fehist = hmmmar(X, T; K = 6, covtype = :full)

Gamma, Xi = hmmdecode(Xnew, Tnew, hmm)                    # state probabilities
vpath     = hmmdecode(Xnew, Tnew, hmm; type = :viterbi)   # Viterbi path

fo  = getFractionalOccupancy(Gamma, T)       # N × K
lt  = getStateLifeTimes(vpath, T, hmm.K)     # visit durations per state
sr  = getSwitchingRate(Gamma, T)
mu  = getMean(hmm, 1)
cov, corr = getFuncConn(hmm, 1)
fe  = hmmfe(X, T, hmm)                       # free energy

# Simulate
X, truestates = simhmm([1000, 1000], P, Pi, means, covs)
X, truestates = simhmmmar([1000], hmm)
```

Data can also be passed as a vector of matrices, one per segment:
`hmmmar([X1, X2, X3]; K = 4)`.

## Options

Keyword arguments to `hmmmar` (or fields of `HMMOptions`) keep the MATLAB
names:

| option | default | meaning |
|---|---|---|
| `K` | required | number of states |
| `covtype` | `:full` (1 channel: `:diag`) | `:full`, `:diag`, `:sharedfull`, `:shareddiag` (`:uniquefull`/`:uniquediag` accepted) |
| `zeromean` | `false` | fix state means at zero |
| `standardise` | `true` | z-score each segment |
| `cyc` | 500 | maximum variational cycles |
| `tol` | 1e-5 | stop when the relative free-energy change is below this |
| `initrep`, `initcyc` | 5, 10 | random restarts and cycles per restart |
| `DirichletDiag` | 10 | prior weight on staying in a state |
| `PriorWeightingP`, `PriorWeightingPi` | 1 | scale of the Dirichlet priors |
| `verbose` | `false` | print the free energy each cycle |
| `rng` | default RNG | for reproducible initialisation |

## How it maps to the MATLAB code

| MATLAB | Julia |
|---|---|
| `hmmmar.m`, `hmmmar_init.m`, `initGamma_random.m` | `hmmmar`, `initGamma_random` (`src/train.jl`) |
| `hmmtrain.m` | `hmmtrain!` |
| `hsinference.m`, `fb_Gamma_inference.m` | `hsinference`, `forward_backward` |
| `obsinit.m`, `obsupdate.m`, `updateW.m`, `updateOmega.m`, `obslike.m` | `src/gaussian.jl` |
| `hmmhsinit.m`, `hsupdate.m` | `src/hidden.jl` |
| `evalfreeenergy.m`, `hmmfe.m` | `freeenergy`, `hmmfe` |
| `hmmdecode.m` | `hmmdecode` |
| `simhmmmar.m` | `simhmm`, `simhmmmar` |
| `utils/analysis/*` | `src/analysis.jl` |

The model and priors follow the toolbox: Gaussian prior N(0, (range/2)²) on
each state mean, Wishart (full) or Gamma (diagonal) priors on the precision
with shape `ndim - 0.9` and rate set from the data range, and Dirichlet
priors on the transition matrix with `DirichletDiag` on the diagonal.

Known differences from the MATLAB code:

- The E-step uses exp(E[log P]) without renormalising the rows, which is the
  exact variational update. The MATLAB code renormalises `hmm.P` first. The
  reported `hmm.P` is renormalised, as in MATLAB.
- The free energy keeps every constant (for example the `d log 2` term of the
  Wishart expected log-determinant), so its value differs from MATLAB's by a
  constant, but it is exact and never increases during training.
- Initialisation keeps the best of the `initrep` short runs and continues
  training it, rather than restarting from its state time course.

## Tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The tests check forward-backward and Viterbi against brute-force enumeration,
the KL divergences against known identities, the expected log-likelihood
against a Monte Carlo estimate, that the free energy never increases, and that
states, means and covariances are recovered from simulated data for every
covariance type.

## Roadmap

1. ~~Gaussian HMM with variational Bayes~~ (this version)
2. Time-delay embedded HMM (`embeddedlags`, `pca`)
3. MAR observation model (`order`, `orderoffset`, `timelag`, ARD priors)
4. Spectral estimation (`hmmspectramt`, `hmmspectramar`)

Not planned yet: stochastic inference, episodic HMM, TUDA,
logistic/Poisson observation models, cross-validation.

## License

GPL-3.0, the same as HMM-MAR, from which this is derived.
