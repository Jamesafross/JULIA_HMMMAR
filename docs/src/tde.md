# Time-delay embedded HMM

A plain Gaussian HMM only sees the covariance between channels at a single
time point. Time-delay embedding adds lagged copies of each channel, so a
state can also describe the autocorrelation, which is what tells rhythms of
different frequencies apart. This is the TDE-HMM used for MEG.

```julia
hmm, Gamma = hmmmar(X, T; K = 3, embeddedlags = -7:7, pca = 0.9, dropstates = true)
Gamma = padGamma(Gamma, T, hmm)   # back to the original length
```

- `embeddedlags` are the lags in samples. `-7:7` adds 15 copies of each channel.
- `pca` reduces the embedded data before fitting: a whole number keeps that
  many components, a number between 0 and 1 keeps that fraction of the variance.
- `dropstates = true` removes states that end up with almost no time points.

As in MATLAB:

- `zeromean` defaults to `true` with embedding, and `covtype` must be `:full`;
- each segment of `Gamma` is shorter by the embedding span (here 14 samples)
  until it is padded with [`padGamma`](@ref).

[`embeddata`](@ref) does the embedding on its own if you want to look at it.
