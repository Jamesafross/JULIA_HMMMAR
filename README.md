# HMMMAR.jl

A Julia port of the OHBA [HMM-MAR](https://github.com/OHBA-analysis/HMM-MAR)
MATLAB toolbox: hidden Markov models estimated by variational Bayes.

**Status: milestones 1–2.** The Gaussian observation model (`order = 0` in
the MATLAB toolbox) works with all four covariance types, as does the
time-delay embedded HMM (TDE-HMM) with optional PCA and `dropstates`. A
beta-burst detection pipeline is included. MAR observation models and spectra
are next (see the roadmap below).

**Documentation:** https://jamesafross.github.io/JULIA_HMMMAR/dev/ (every
public function, with a getting-started guide). To build it locally:

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```

## Quick start

```julia
using HMMMAR

# X: (sum(T) × channels) data, T: lengths of each session/trial
hmm, Gamma, Xi, vpath, fehist = hmmmar(X, T; K = 6, covtype = :full)

Gamma, Xi = hmmdecode(Xnew, Tnew, hmm)                    # state probabilities
vpath     = hmmdecode(Xnew, Tnew, hmm; type = :viterbi)   # Viterbi path

fo  = getFractionalOccupancy(Gamma, T)       # N × K
lt  = getStateLifeTimes(vpath, T)            # visit durations per state
it  = getStateIntervalTimes(Gamma, T; threshold_Gamma = 2/3)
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

### Time-delay embedded HMM

```julia
hmm, Gamma = hmmmar(X, T; K = 3, embeddedlags = -7:7, pca = 0.9, dropstates = true)
Gamma = padGamma(Gamma, T, hmm)   # back to the original length
```

As in MATLAB, `zeromean` defaults to `true` and `covtype` must be `:full`
with embedding, and each segment of `Gamma` is shorter by the embedding span
until it is padded.

## Beta-burst pipeline

`hmm_burst_detect_and_stats(data, fs; ...)` is the Julia version of the
MATLAB burst pipeline: for each region of a regions × time matrix it
downsamples to 100 Hz, splits into 4 s dummy trials, fits a 3-state TDE-HMM
with lags -11:11, picks the state whose Γ correlates best with the 13–30 Hz
Morlet envelope, thresholds Γ at 2/3 and returns burst duration, rate,
amplitude and interval per region, plus their mean, std, skewness and
kurtosis across regions. All of these settings are keyword arguments.

To run it on a file:

```
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=scripts -t auto scripts/beta_bursts.jl mydata.mat 500
```

`scripts/beta_bursts.jl` reads .mat (including v7.3), .npz, .npy, .csv,
.tsv and .txt files. In .mat/.npz files it uses the largest matrix unless a
variable name is given as the third argument, and reads the sampling rate
from a variable such as `fs` or `sampling_freq` if present. Data are expected
as regions × time and transposed automatically if time is the first
dimension. Settings are at the top of the script. It prints the summary and
writes `<file>_bursts_regions.csv`, `<file>_bursts_stats.csv` and
`<file>_bursts.mat` (with burst masks and state time courses). With `-t auto`
regions are fitted in parallel. The `[sources]` entry in `scripts/Project.toml`
needs Julia 1.11 or later; on 1.10 run `Pkg.develop(path = ".")` in that
environment instead.

Differences from the MATLAB pipeline, all small:

- Downsampling uses DSP.jl's polyphase `resample`, whose anti-aliasing filter
  is close to but not the same as MATLAB's.
- The Morlet transform is a direct implementation of MATLAB's `'amor'`
  wavelet with 10 voices per octave; the frequency grid follows the same rule
  but may not match MATLAB's to the last decimal.
- Lifetimes and intervals are computed over the whole padded Γ. The MATLAB
  code passes the padded length as `T` with `embeddedlags` set, which makes
  `getStateLifeTimes` ignore the last 22 samples.
- A final dummy trial too short to embed is merged into the previous one.
- The MATLAB amplitude step fails when a region has no bursts; here it gives
  `NaN`, and NaNs are skipped in the summary statistics.

## Options

Keyword arguments to `hmmmar` (or fields of `HMMOptions`) keep the MATLAB
names:

| option | default | meaning |
|---|---|---|
| `K` | required | number of states |
| `covtype` | `:full` (1 channel: `:diag`) | `:full`, `:diag`, `:sharedfull`, `:shareddiag` (`:uniquefull`/`:uniquediag` accepted) |
| `zeromean` | `false` (`true` with embedding) | fix state means at zero |
| `standardise` | `true` | z-score each segment |
| `cyc` | 500 | maximum variational cycles |
| `tol` | 1e-5 | stop when the relative free-energy change is below this |
| `initrep`, `initcyc` | 5, 10 | random restarts and cycles per restart |
| `DirichletDiag` | 10 | prior weight on staying in a state |
| `embeddedlags` | `[0]` | lags for time-delay embedding, e.g. `-7:7` |
| `pca` | 0 | PCA after embedding: number of components, or a variance fraction in (0, 1) |
| `standardise_pc` | `standardise` | z-score the principal components |
| `dropstates` | `false` | remove states with almost no time points |
| `Fs` | 1 | sampling frequency (stored for analysis) |
| `PriorWeightingP`, `PriorWeightingPi` | 1 | scale of the Dirichlet priors |
| `verbose` | `false` | print the free energy each cycle |
| `rng` | default RNG | for reproducible initialisation |

## How it maps to the MATLAB code

| MATLAB | Julia |
|---|---|
| `hmmmar.m`, `hmmmar_init.m`, `initGamma_random.m` | `hmmmar`, `initGamma_random` (`src/train.jl`) |
| `hmmtrain.m` | `hmmtrain!` |
| `hsinference.m`, `fb_Gamma_inference.m` | `hsinference`, `forward_backward` |
| `obsinit.m`, `obsupdate.m`, `updateW.m`, `updateOmega.m`, `obslike.m` | `src/gaussian_observations.jl` |
| `hmmhsinit.m`, `hsupdate.m` | `src/markov_chain.jl` |
| `evalfreeenergy.m`, `hmmfe.m` | `freeenergy`, `hmmfe` |
| `hmmdecode.m` | `hmmdecode` |
| `simhmmmar.m` | `simhmm`, `simhmmmar` |
| `utils/analysis/*`, `padGamma.m` | `src/state_statistics.jl` |
| `embeddata.m`, `highdim_pca.m`, `standardisedata.m` | `src/preprocessing.jl` |
| `downsampledata.m`, `getactivestates.m` | `downsampledata`, `dropstates!` |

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
covariance type. For the TDE-HMM they check that states that differ only in
their autocorrelation are separated (which a plain Gaussian HMM cannot do),
and the burst pipeline is checked on simulated 20 Hz bursts with known timing.

## Roadmap

1. ~~Gaussian HMM with variational Bayes~~
2. ~~Time-delay embedded HMM (`embeddedlags`, `pca`)~~ and the beta-burst pipeline
3. MAR observation model (`order`, `orderoffset`, `timelag`, ARD priors)
4. Spectral estimation (`hmmspectramt`, `hmmspectramar`)

Not planned yet: stochastic inference, episodic HMM, TUDA,
logistic/Poisson observation models, cross-validation.

## License

GPL-3.0, the same as HMM-MAR, from which this is derived.
