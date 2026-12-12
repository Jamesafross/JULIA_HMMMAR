# Options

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

You can also build the options yourself and pass them in:

```julia
opts = HMMOptions(K = 4, covtype = :diag)
hmm, Gamma = hmmmar(X, T, opts)
```

See [`HMMOptions`](@ref).
