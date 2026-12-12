# HMMMAR.jl

```@docs
HMMMAR
```

What works now:

- the Gaussian observation model (`order = 0` in the MATLAB toolbox) with
  all four covariance types: `:full`, `:diag`, `:sharedfull`, `:shareddiag`;
- the time-delay embedded HMM (TDE-HMM), with optional PCA and `dropstates`;
- state statistics: fractional occupancy, life times, interval times,
  switching rates, means and functional connectivity;
- simulation from a known or a trained HMM;
- a beta-burst detection pipeline (`hmm_burst_detect_and_stats`), the Julia
  version of the MATLAB burst pipeline.

MAR observation models and spectral estimation are next.

## Installation

HMMMAR is not in the General registry yet, so add it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/jamesafross/julia_hmmmar")
```

It needs Julia 1.10 or later.

## Where to go next

- [Getting started](@ref) fits, decodes and summarises an HMM in a few lines.
- [Time-delay embedded HMM](@ref) shows the TDE-HMM used for oscillatory data.
- [Beta-burst pipeline](@ref) explains the burst detection, and how to run
  it on a file from the command line.
- [Options](@ref) lists every training option.
- [Coming from MATLAB](@ref) maps the MATLAB files to Julia functions and
  lists the small differences.
- [API reference](@ref) documents every exported function and type.

## Licence

GPL-3.0, the same as HMM-MAR, from which this is derived.
