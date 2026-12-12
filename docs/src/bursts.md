# Beta-burst pipeline

[`hmm_burst_detect_and_stats`](@ref) is the Julia version of the MATLAB
burst pipeline. For each region of a `regions × time` matrix it:

1. downsamples to 100 Hz;
2. splits the data into 4 s dummy trials;
3. fits a 3-state TDE-HMM with lags `-11:11`;
4. picks the burst state: the state whose probability correlates best with
   the 13–30 Hz Morlet amplitude envelope;
5. marks bursts where that probability is above 2/3;
6. returns burst duration, rate, amplitude and the interval between bursts
   per region, plus their mean, standard deviation, skewness and kurtosis
   across regions.

Every one of these settings is a keyword argument (see the reference below).

```julia
using HMMMAR
result = hmm_burst_detect_and_stats(data, 600)   # data: regions × time, 600 Hz
```

A region whose HMM cannot be fitted (for example a signal with no bursts at
all) is marked as failed with a reason, and the other regions carry on.

## Running it on a file

```
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=scripts -t auto scripts/beta_bursts.jl mydata.mat 500
```

`scripts/beta_bursts.jl` reads `.mat` (including v7.3), `.npz`, `.npy`,
`.csv`, `.tsv` and `.txt` files.

- In `.mat` and `.npz` files it uses the largest matrix, unless you give a
  variable name as the third argument.
- It reads the sampling rate from a variable such as `fs` or
  `sampling_freq` if there is one; otherwise give it as the second argument.
- Data should be `regions × time`. If time is the first dimension the matrix
  is transposed for you.
- With `-t auto` regions are fitted in parallel.

It prints a summary and writes `<file>_bursts_regions.csv`,
`<file>_bursts_stats.csv` and `<file>_bursts.mat` (with the burst masks and
state time courses). Settings are at the top of the script.

The `[sources]` entry in `scripts/Project.toml` needs Julia 1.11 or later.
On 1.10 run `Pkg.develop(path = ".")` in that environment instead.

## Differences from the MATLAB pipeline

All small:

- Downsampling uses DSP.jl's polyphase `resample`, whose anti-aliasing
  filter is close to but not the same as MATLAB's.
- The Morlet transform is a direct implementation of MATLAB's `'amor'`
  wavelet with 10 voices per octave. The frequency grid follows the same
  rule but may not match MATLAB's to the last decimal.
- Life times and intervals are computed over the whole padded Γ. The MATLAB
  code passes the padded length as `T` with `embeddedlags` set, which makes
  `getStateLifeTimes` ignore the last 22 samples.
- A final dummy trial too short to embed is merged into the previous one.
- The MATLAB amplitude step fails when a region has no bursts. Here it
  gives `NaN`, and NaNs are skipped in the summary statistics.

## Signal helpers

The pipeline uses these, and you can call them yourself:
[`downsampledata`](@ref), [`cwt_morlet`](@ref), [`cwt_frequencies`](@ref)
and [`band_envelope`](@ref).
