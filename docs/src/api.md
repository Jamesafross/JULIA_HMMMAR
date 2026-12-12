# API reference

Every exported function and type, grouped by what it is for.

## Training and decoding

```@docs
hmmmar
hmmdecode
hmmfe
initGamma_random
```

## Options and model types

```@docs
HMMOptions
HMM
GaussianState
WishartPosterior
GammaPosterior
```

## State statistics

```@docs
getFractionalOccupancy
getStateLifeTimes
getStateIntervalTimes
getSwitchingRate
getTransProbs
getMean
getFuncConn
vpath_from_gamma
padGamma
```

## Simulation

```@docs
simhmm
simhmmmar
```

## Preprocessing and signal helpers

```@docs
embeddata
downsampledata
cwt_morlet
cwt_frequencies
band_envelope
```

## Beta bursts

```@docs
hmm_burst_detect_and_stats
```

## Index

```@index
Pages = ["api.md"]
```
