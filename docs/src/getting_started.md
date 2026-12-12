# Getting started

## Data layout

Data are a matrix with one row per time point and one column per channel
(`sum(T) × channels`), plus a vector `T` with the length of each session or
trial. The segments are stacked one after the other in the matrix, and the
HMM never links the end of one segment to the start of the next.

You can also pass a vector of matrices, one per segment, and leave out `T`:

```julia
hmm, Gamma = hmmmar([X1, X2, X3]; K = 4)
```

## Fit a model

```julia
using HMMMAR

hmm, Gamma, Xi, vpath, fehist = hmmmar(X, T; K = 6, covtype = :full)
```

- `hmm` is the trained model (an [`HMM`](@ref)).
- `Gamma` holds the state probabilities, one row per time point.
- `Xi` holds the joint probabilities of consecutive states.
- `vpath` is the most likely state at each time point.
- `fehist` is the free energy after each training cycle. It should never go up.

All options are keyword arguments with the MATLAB names; see [Options](@ref).

## Decode new data

```julia
Gamma, Xi = hmmdecode(Xnew, Tnew, hmm)                   # state probabilities
vpath     = hmmdecode(Xnew, Tnew, hmm; type = :viterbi)  # Viterbi path
fe        = hmmfe(Xnew, Tnew, hmm)                       # free energy
```

## Summarise the states

```julia
fo  = getFractionalOccupancy(Gamma, T)      # time spent in each state, per segment
lt  = getStateLifeTimes(vpath, T)           # how long each visit lasts
it  = getStateIntervalTimes(Gamma, T; threshold_Gamma = 2/3)  # time between visits
sr  = getSwitchingRate(Gamma, T)            # how often the state changes
P   = getTransProbs(hmm)                    # transition matrix
mu  = getMean(hmm, 1)                       # mean of state 1
cov, corr = getFuncConn(hmm, 1)             # covariance and correlation of state 1
```

## Simulate data

From a transition matrix `P`, initial probabilities `Pi` and a mean and
covariance per state:

```julia
X, true_states = simhmm([1000, 1000], P, Pi, means, covs)
```

Or from a trained model:

```julia
X, true_states = simhmmmar([1000], hmm)
```

Simulating from known states and fitting them again is a good way to check
that a setting of the options can recover what you expect.

## Running the tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The tests check forward-backward and Viterbi against brute-force
enumeration, the KL divergences against known identities, the expected
log-likelihood against a Monte Carlo estimate, that the free energy never
increases, and that states, means and covariances are recovered from
simulated data for every covariance type.
