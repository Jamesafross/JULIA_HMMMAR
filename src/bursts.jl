# Preprocessing helpers (downsampling, wavelet envelope) and the beta-burst
# pipeline: a TDE-HMM per channel, the state that tracks the beta envelope is
# taken as the burst state, and burst statistics are computed from it.

using DSP: resample
using FFTW: fft, ifft, fftfreq

"""
    downsampledata(X, T, fs_new, fs_data) -> (Xnew, Tnew)

Resample every segment and channel of `X` (time × channels) from `fs_data`
to `fs_new` Hz with an anti-aliasing polyphase filter (downsampledata.m,
which uses MATLAB's `resample`). New segment lengths are `ceil(T * fs_new / fs_data)`.
"""
function downsampledata(X::AbstractMatrix, T, fs_new::Real, fs_data::Real)
    old_lengths = T isa Integer ? [T] : collect(Int, T)
    fs_new == fs_data && return Matrix{Float64}(X), old_lengths
    rate = rationalize(fs_new / fs_data; tol = 1e-12)
    new_lengths = [ceil(Int, t * fs_new / fs_data - 1e-9) for t in old_lengths]
    Xnew = zeros(sum(new_lengths), size(X, 2))
    for (old_rows, new_rows) in zip(segment_ranges(old_lengths), segment_ranges(new_lengths)),
        channel in axes(X, 2)
        resampled = resample(Vector{Float64}(X[old_rows, channel]), rate)
        n_copied = min(length(resampled), length(new_rows))
        Xnew[new_rows[1:n_copied], channel] .= resampled[1:n_copied]
        # If resampling came out a sample short, repeat the last value.
        if n_copied < length(new_rows)
            Xnew[new_rows[(n_copied + 1):end], channel] .= resampled[end]
        end
    end
    return Xnew, new_lengths
end

"""
    cwt_frequencies(fs; voices_per_octave = 10, omega0 = 6)

Frequency grid of an analytic Morlet ("amor") wavelet transform laid out as
MATLAB's `cwt` does by default: `voices_per_octave` frequencies per octave,
counting down from the highest frequency at which the wavelet still has half
its peak value at the Nyquist frequency.
"""
function cwt_frequencies(fs::Real; voices_per_octave::Integer = 10, omega0::Real = 6,
                         fmin::Real = 2 * fs / 1000)
    fmax = omega0 / (omega0 + sqrt(2 * log(2))) * fs / 2
    n_freqs = floor(Int, voices_per_octave * log2(fmax / fmin)) + 1
    return [fmax * 2.0^(-k / voices_per_octave) for k in 0:(n_freqs - 1)]
end

"""
    cwt_morlet(x, fs, freqs; omega0 = 6) -> (length(freqs) × length(x)) complex

Analytic Morlet wavelet transform with L1 normalisation (as MATLAB's
`cwt(x, 'amor', fs)`): a sinusoid of amplitude A at one of `freqs` gives
coefficients of modulus ≈ A at that frequency. The signal is extended
symmetrically at both ends to reduce edge effects.
"""
function cwt_morlet(x::AbstractVector, fs::Real, freqs::AbstractVector; omega0::Real = 6)
    n = length(x)
    pad = min(n ÷ 2, n - 1)
    extended = vcat(reverse(x[1:pad]), x, reverse(x[(n - pad + 1):n]))
    spectrum = fft(Vector{Float64}(extended))
    angular_freqs = 2pi .* fftfreq(length(extended), fs)
    coefficients = zeros(ComplexF64, length(freqs), n)
    wavelet = zeros(length(extended))   # the wavelet in the frequency domain
    for (i, f) in enumerate(freqs)
        scale = omega0 / (2pi * f)
        @. wavelet = ifelse(angular_freqs > 0, 2 * exp(-(scale * angular_freqs - omega0)^2 / 2), 0.0)
        coefficients[i, :] .= ifft(spectrum .* wavelet)[(pad + 1):(pad + n)]
    end
    return coefficients
end

"""
    band_envelope(x, fs; band = (13, 30)) -> Vector

Mean modulus of the Morlet wavelet coefficients over the frequencies of the
default grid that lie strictly inside `band` (the beta envelope in the
MATLAB pipeline).
"""
function band_envelope(x::AbstractVector, fs::Real; band = (13, 30))
    freqs = filter(f -> band[1] < f < band[2], cwt_frequencies(fs))
    isempty(freqs) && throw(ArgumentError("no wavelet frequencies inside $band Hz at fs = $fs"))
    return vec(mean(abs.(cwt_morlet(x, fs, freqs)); dims = 1))
end

"""`x` centred and scaled to unit standard deviation."""
zscore(x::AbstractVector) = (x .- mean(x)) ./ std(x)

"""Sample skewness, biased (MATLAB `skewness(x)`)."""
function skewness(x::AbstractVector)
    deviations = x .- mean(x)
    return mean(deviations .^ 3) / mean(deviations .^ 2)^1.5
end

"""Sample kurtosis, biased and not excess (MATLAB `kurtosis(x)`, 3 for a Gaussian)."""
function kurtosis(x::AbstractVector)
    deviations = x .- mean(x)
    return mean(deviations .^ 4) / mean(deviations .^ 2)^2
end

"""Mean, standard deviation, skewness and kurtosis of the finite values of x."""
function moment_stats(x::AbstractVector)
    finite = filter(isfinite, x)
    isempty(finite) && return fill(NaN, 4)
    length(finite) == 1 && return [finite[1], NaN, NaN, NaN]
    return [mean(finite), std(finite), skewness(finite), kurtosis(finite)]
end

"""
    dummy_trials(n, trial_length, min_length) -> Vector{Int}

Split `n` samples into dummy trials of `trial_length` samples (the
"temporally local variance normalisation" trick). A remainder shorter than
`min_length` (too short to embed) is merged into the previous trial.
"""
function dummy_trials(n::Integer, trial_length::Integer, min_length::Integer)
    n_full = n ÷ trial_length
    T = fill(trial_length, n_full)
    remainder = n - n_full * trial_length
    if remainder > 0
        if remainder >= min_length || isempty(T)
            push!(T, remainder)
        else
            T[end] += remainder
        end
    end
    return T
end

"""
    burst_amplitudes(mask, envelope) -> Vector{Float64}

Peak envelope value of each burst, following the MATLAB pipeline: bursts
are the runs of `true` in `mask`, and runs cut off by the start or end of
the recording are left out.
"""
function burst_amplitudes(mask::AbstractVector{Bool}, envelope::AbstractVector)
    changes = diff(Int.(mask))
    starts = findall(==(1), changes)
    ends = findall(==(-1), changes)
    (isempty(starts) || isempty(ends)) && return Float64[]
    starts[1] > ends[1] && popfirst!(ends)   # a burst already going at the start
    (isempty(starts) || isempty(ends)) && return Float64[]
    starts[end] > ends[end] && pop!(starts)   # a burst still going at the end
    n_bursts = min(length(starts), length(ends))
    burst_envelope = envelope .* mask
    return [maximum(view(burst_envelope, starts[b]:ends[b])) for b in 1:n_bursts]
end

"""
    hmm_burst_detect_and_stats(data, fs; kwargs...) -> NamedTuple

Julia version of the MATLAB `hmm_burst_detect_and_stats` pipeline for
beta-burst detection with a time-delay embedded HMM, run separately on each
channel/region.

`data` is (regions × time), sampled at `fs` Hz. For each region:

1. subtract the mean, downsample to `new_fs` Hz (default 100) and z-score;
2. split into dummy trials of `trial_length` seconds (default 4), so that
   standardisation is local in time;
3. fit an HMM with `K` states (default 3) on the time-delay embedded signal
   (`embeddedlags = -lags:lags`, default `lags = 11`; zero mean, full
   covariance, `dropstates`, `DirichletDiag = 10`);
4. pad Γ back to full length and compute the beta envelope (mean Morlet
   amplitude between `band` = (13, 30) Hz);
5. take as the burst state the one whose Γ correlates best with the envelope,
   and mark bursts where its Γ exceeds `gamma_thresh` (default 2/3);
6. compute mean burst duration (ms), burst rate (bursts per second), mean
   burst amplitude (peak envelope) and mean time between bursts (ms).

Returns a NamedTuple with:

- `stats`: 4 × 4 matrix, rows mean, std, skewness, kurtosis across regions;
  columns duration, rate, amplitude, interval (`stat_rows`, `stat_cols` name
  them). `stats[:, 1:2]` is the 4 × 2 matrix of the MATLAB function.
- per region: `burst_dur`, `burst_rate`, `burst_amp`, `burst_interval`,
  `corr_vals`, `burst_state`, `burst_fo` (fraction of time in bursts),
  `n_states` (states left after `dropstates`), `collapsed` (regions whose
  HMM ended with one state) and `failed` with `failure_reason` (regions that
  could not be analysed: NaN/Inf or constant data, or an error while fitting;
  the reason is `""` for the others). Collapsed and failed regions get `NaN`
  statistics and are left out of `stats`, so one bad region never stops the
  others from being analysed;
- `burst_mask` (regions × time), `Gamma` and `hmm` per region (an empty
  matrix and `nothing` for failed regions), `envelope` (regions × time),
  `fs` (the downsampled rate) and `T` (the dummy trials).

Other keyword arguments: `regions` (subset of rows to analyse), `seed` (for
reproducible initialisation; each region uses `seed + region`),
`threaded = true` (fit regions in parallel with `Threads.@threads`),
`verbose`, and any further `hmmmar` options via `hmm_options` (a NamedTuple).
"""
function hmm_burst_detect_and_stats(data::AbstractMatrix, fs::Real;
        new_fs::Real = 100, trial_length::Real = 4, lags::Integer = 11, K::Integer = 3,
        DirichletDiag::Real = 10, gamma_thresh::Real = 2 / 3, band = (13, 30),
        regions = axes(data, 1), seed::Integer = 1, threaded::Bool = true,
        verbose::Bool = true, hmm_options::NamedTuple = NamedTuple())
    X = Matrix{Float64}(transpose(data[regions, :]))      # time × regions
    region_ids = collect(regions)
    n_regions = size(X, 2)
    failure_reason = [data_problem(view(X, :, r)) for r in 1:n_regions]

    # Downsample only the usable regions (NaN would spread through the filter),
    # with their mean removed: the filter treats the signal as 0 outside the
    # recording, so a large mean would make a step at both ends.
    X .-= mean(X; dims = 1)
    usable = findall(isempty, failure_reason)
    downsampled = zeros(ceil(Int, size(X, 1) * new_fs / fs - 1e-9), n_regions)
    if !isempty(usable)
        downsampled[:, usable], _ = downsampledata(X[:, usable], [size(X, 1)], new_fs, fs)
    end
    n_samples = size(downsampled, 1)
    embedding_span = 2 * lags
    Tcat = dummy_trials(n_samples, round(Int, trial_length * new_fs), embedding_span + 2)

    # Fit one HMM per region (in parallel if asked). A region that fails gets
    # a failure reason; the others carry on.
    hmms = Vector{Union{HMM, Nothing}}(nothing, n_regions)
    Gammas = [zeros(n_samples, 0) for _ in 1:n_regions]
    envelopes = zeros(n_regions, n_samples)
    n_states = zeros(Int, n_regions)
    function fit_region(r)
        isempty(failure_reason[r]) || return
        verbose && println("Calculating HMM output for region $(region_ids[r])")
        try
            hmm, Gamma, envelope = fit_burst_hmm(downsampled[:, r], Tcat;
                new_fs, lags, K, DirichletDiag, band,
                rng = MersenneTwister(seed + region_ids[r]), hmm_options)
            hmms[r] = hmm
            n_states[r] = hmm.K
            Gammas[r] = Gamma
            envelopes[r, :] .= envelope
        catch e
            e isa InterruptException && rethrow()
            failure_reason[r] = "HMM error: " * sprint(showerror, e)
            verbose && println("Region $(region_ids[r]): ", failure_reason[r])
        end
        return
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads for r in 1:n_regions
            fit_region(r)
        end
    else
        foreach(fit_region, 1:n_regions)
    end
    failed = .!isempty.(failure_reason)

    # Burst statistics of each region that has a burst state.
    burst_dur = fill(NaN, n_regions)
    burst_rate = fill(NaN, n_regions)
    burst_amp = fill(NaN, n_regions)
    burst_interval = fill(NaN, n_regions)
    corr_vals = fill(NaN, n_regions)
    burst_state = zeros(Int, n_regions)
    burst_mask = falses(n_regions, n_samples)
    burst_fo = fill(NaN, n_regions)
    collapsed = falses(n_regions)
    for r in 1:n_regions
        failed[r] && continue
        if size(Gammas[r], 2) == 1
            # dropstates left a single state: there is nothing to call a burst
            collapsed[r] = true
            verbose && println("Region $(region_ids[r]): the HMM collapsed to one state; ",
                               "its burst statistics are set to NaN")
            continue
        end
        region = region_burst_stats(Gammas[r], envelopes[r, :], new_fs, gamma_thresh)
        burst_state[r] = region.state
        corr_vals[r] = region.correlation
        burst_mask[r, :] .= region.mask
        burst_fo[r] = mean(region.mask)
        burst_dur[r] = region.duration_ms
        burst_rate[r] = region.rate_per_s
        burst_amp[r] = region.amplitude
        burst_interval[r] = region.interval_ms
    end

    stats = hcat(moment_stats(burst_dur), moment_stats(burst_rate),
                 moment_stats(burst_amp), moment_stats(burst_interval))
    return (; stats, stat_rows = (:mean, :std, :skewness, :kurtosis),
            stat_cols = (:duration_ms, :rate_per_s, :amplitude, :interval_ms),
            burst_dur, burst_rate, burst_amp, burst_interval, corr_vals, burst_state,
            burst_fo, n_states, collapsed, failed, failure_reason, burst_mask,
            Gamma = Gammas, hmm = hmms, envelope = envelopes,
            fs = Float64(new_fs), T = Tcat, regions = region_ids)
end

"""
    data_problem(x) -> String

Why one region's raw signal `x` cannot be analysed (NaN/Inf values, or a
constant signal), or `""` if it is fine.
"""
function data_problem(x::AbstractVector)
    all(isfinite, x) || return "data contain NaN or Inf values"
    std(x) == 0 && return "data are constant"
    return ""
end

"""
    fit_burst_hmm(x, T; new_fs, lags, K, DirichletDiag, band, rng, hmm_options)
        -> (hmm, Gamma, envelope)

Steps 3 and 4 of [`hmm_burst_detect_and_stats`](@ref) for one region's
downsampled signal `x` split into dummy trials `T`: z-score it, fit the
TDE-HMM, pad Γ back to the full length and compute the beta envelope.
Throws an error if the signal is constant or the fit gives NaN.
"""
function fit_burst_hmm(x::AbstractVector, T; new_fs, lags, K, DirichletDiag, band, rng,
                       hmm_options::NamedTuple = NamedTuple())
    std(x) > 0 || error("data are constant after downsampling")
    x = zscore(x)
    hmm, Gamma = hmmmar(x, T; K, standardise = true, Fs = new_fs,
                        embeddedlags = -lags:lags, zeromean = true, covtype = :full,
                        dropstates = true, DirichletDiag, rng, hmm_options...)
    all(isfinite, Gamma) || error("the HMM state probabilities contain NaN")
    envelope = band_envelope(x, new_fs; band)
    return hmm, padGamma(Gamma, T, hmm), envelope
end

"""
    region_burst_stats(Gamma, envelope, fs, gamma_thresh) -> NamedTuple

Steps 5 and 6 of [`hmm_burst_detect_and_stats`](@ref) for one region with at
least two states: the burst state is the one whose probability correlates
best with the beta `envelope`, and bursts are where that probability is
above `gamma_thresh`. Returns the burst `state`, its `correlation` with the
envelope, the burst `mask` and the mean `duration_ms`, `rate_per_s`,
`amplitude` and `interval_ms` (`NaN` when there are none).
"""
function region_burst_stats(Gamma::AbstractMatrix, envelope::AbstractVector, fs::Real,
                            gamma_thresh::Real)
    n_samples = size(Gamma, 1)
    correlations = [std(Gamma[:, k]) > 0 ? cor(Gamma[:, k], envelope) : -Inf
                    for k in axes(Gamma, 2)]
    state = argmax(correlations)
    mask = Gamma[:, state] .> gamma_thresh
    lifetimes = getStateLifeTimes(Gamma, [n_samples]; threshold_Gamma = gamma_thresh)[state]
    amplitudes = burst_amplitudes(mask, envelope)
    intervals = getStateIntervalTimes(Gamma, [n_samples]; threshold_Gamma = gamma_thresh)[state]
    return (; state, correlation = correlations[state], mask,
            duration_ms = isempty(lifetimes) ? NaN : mean(lifetimes) * 1000 / fs,
            rate_per_s = length(lifetimes) / (n_samples / fs),
            amplitude = isempty(amplitudes) ? NaN : mean(amplitudes),
            interval_ms = isempty(intervals) ? NaN : mean(intervals) * 1000 / fs)
end
