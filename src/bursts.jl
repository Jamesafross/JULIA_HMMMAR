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
    Tv = T isa Integer ? [T] : collect(Int, T)
    fs_new == fs_data && return Matrix{Float64}(X), Tv
    rate = rationalize(fs_new / fs_data; tol = 1e-12)
    Tnew = [ceil(Int, t * fs_new / fs_data - 1e-9) for t in Tv]
    Xnew = zeros(sum(Tnew), size(X, 2))
    for (r1, r2) in zip(segment_ranges(Tv), segment_ranges(Tnew)), c in axes(X, 2)
        y = resample(Vector{Float64}(X[r1, c]), rate)
        n = min(length(y), length(r2))
        Xnew[r2[1:n], c] .= y[1:n]
        n < length(r2) && (Xnew[r2[(n + 1):end], c] .= y[end])
    end
    return Xnew, Tnew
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
    nf = floor(Int, voices_per_octave * log2(fmax / fmin)) + 1
    return [fmax * 2.0^(-k / voices_per_octave) for k in 0:(nf - 1)]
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
    xe = vcat(reverse(x[1:pad]), x, reverse(x[(n - pad + 1):n]))
    N = length(xe)
    Xf = fft(Vector{Float64}(xe))
    w = 2pi .* fftfreq(N, fs)
    W = zeros(ComplexF64, length(freqs), n)
    psi = zeros(N)
    for (i, f) in enumerate(freqs)
        s = omega0 / (2pi * f)
        @. psi = ifelse(w > 0, 2 * exp(-(s * w - omega0)^2 / 2), 0.0)
        W[i, :] .= ifft(Xf .* psi)[(pad + 1):(pad + n)]
    end
    return W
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

zscore(x::AbstractVector) = (x .- mean(x)) ./ std(x)

"""Sample skewness, biased (MATLAB `skewness(x)`)."""
function skewness(x::AbstractVector)
    m = mean(x); d = x .- m
    return mean(d .^ 3) / mean(d .^ 2)^1.5
end

"""Sample kurtosis, biased and not excess (MATLAB `kurtosis(x)`, 3 for a Gaussian)."""
function kurtosis(x::AbstractVector)
    m = mean(x); d = x .- m
    return mean(d .^ 4) / mean(d .^ 2)^2
end

"""Mean, standard deviation, skewness and kurtosis of the finite values of x."""
function moment_stats(x::AbstractVector)
    v = filter(isfinite, x)
    isempty(v) && return fill(NaN, 4)
    length(v) == 1 && return [v[1], NaN, NaN, NaN]
    return [mean(v), std(v), skewness(v), kurtosis(v)]
end

"""
Split `n` samples into dummy trials of `len` samples (the "temporally local
variance normalisation" trick). A remainder too short to embed is merged
into the previous trial.
"""
function dummy_trials(n::Integer, len::Integer, minlen::Integer)
    nfull = n ÷ len
    T = fill(len, nfull)
    rem_ = n - nfull * len
    if rem_ > 0
        if rem_ >= minlen || isempty(T)
            push!(T, rem_)
        else
            T[end] += rem_
        end
    end
    return T
end

"""Peak envelope value of each burst, following the MATLAB pipeline."""
function burst_amplitudes(mask::AbstractVector{Bool}, envelope::AbstractVector)
    d = diff(Int.(mask))
    starts = findall(==(1), d)
    ends = findall(==(-1), d)
    (isempty(starts) || isempty(ends)) && return Float64[]
    starts[1] > ends[1] && popfirst!(ends)
    (isempty(starts) || isempty(ends)) && return Float64[]
    starts[end] > ends[end] && pop!(starts)
    m = min(length(starts), length(ends))
    benv = envelope .* mask
    return [maximum(view(benv, starts[b]:ends[b])) for b in 1:m]
end

"""
    hmm_burst_detect_and_stats(data, fs; kwargs...) -> NamedTuple

Julia version of the MATLAB `hmm_burst_detect_and_stats` pipeline for
beta-burst detection with a time-delay embedded HMM, run separately on each
channel/region.

`data` is (regions × time), sampled at `fs` Hz. For each region:

1. downsample to `new_fs` Hz (default 100) and z-score;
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
    regs = collect(regions)
    nreg = size(X, 2)
    failure_reason = fill("", nreg)
    for r in 1:nreg
        x = view(X, :, r)
        if !all(isfinite, x)
            failure_reason[r] = "data contain NaN or Inf values"
        elseif std(x) == 0
            failure_reason[r] = "data are constant"
        end
    end
    # Downsample only the usable regions (NaN would spread through the filter).
    usable = findall(isempty, failure_reason)
    Xd = zeros(ceil(Int, size(X, 1) * new_fs / fs - 1e-9), nreg)
    if !isempty(usable)
        Xd[:, usable], _ = downsampledata(X[:, usable], [size(X, 1)], new_fs, fs)
    end
    n = size(Xd, 1)
    span = 2 * lags
    Tcat = dummy_trials(n, round(Int, trial_length * new_fs), span + 2)

    hmms = Vector{Union{HMM, Nothing}}(nothing, nreg)
    Gammas = [zeros(n, 0) for _ in 1:nreg]
    envs = zeros(nreg, n)
    n_states = zeros(Int, nreg)

    fit_region = function (r)
        isempty(failure_reason[r]) || return
        verbose && println("Calculating HMM output for region $(regs[r])")
        try
            x = Xd[:, r]
            std(x) > 0 || error("data are constant after downsampling")
            x = zscore(x)
            hmm, Gamma = hmmmar(x, Tcat; K, standardise = true, Fs = new_fs,
                                embeddedlags = -lags:lags, zeromean = true, covtype = :full,
                                dropstates = true, DirichletDiag,
                                rng = MersenneTwister(seed + regs[r]), hmm_options...)
            all(isfinite, Gamma) || error("the HMM state probabilities contain NaN")
            envelope = band_envelope(x, new_fs; band)
            hmms[r] = hmm
            n_states[r] = hmm.K
            Gammas[r] = padGamma(Gamma, Tcat, hmm)
            envs[r, :] .= envelope
        catch e
            e isa InterruptException && rethrow()
            # Keep the other regions going; the reason is reported per region.
            failure_reason[r] = "HMM error: " * sprint(showerror, e)
            verbose && println("Region $(regs[r]): ", failure_reason[r])
        end
        return
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads for r in 1:nreg
            fit_region(r)
        end
    else
        foreach(fit_region, 1:nreg)
    end
    failed = .!isempty.(failure_reason)

    burst_dur = fill(NaN, nreg); burst_rate = fill(NaN, nreg)
    burst_amp = fill(NaN, nreg); burst_interval = fill(NaN, nreg)
    corr_vals = fill(NaN, nreg); burst_state = zeros(Int, nreg)
    burst_mask = falses(nreg, n)
    burst_fo = fill(NaN, nreg); collapsed = falses(nreg)
    for r in 1:nreg
        failed[r] && continue
        G = Gammas[r]; env = envs[r, :]
        if size(G, 2) == 1
            # dropstates left a single state: there is nothing to call a burst
            collapsed[r] = true
            verbose && println("Region $(regs[r]): the HMM collapsed to one state; ",
                               "its burst statistics are set to NaN")
            continue
        end
        c = [std(G[:, k]) > 0 ? cor(G[:, k], env) : -Inf for k in axes(G, 2)]
        bs = argmax(c)
        burst_state[r] = bs
        corr_vals[r] = c[bs]
        mask = G[:, bs] .> gamma_thresh
        burst_mask[r, :] .= mask
        burst_fo[r] = mean(mask)
        lts = getStateLifeTimes(G, [n]; threshold_Gamma = gamma_thresh)[bs]
        isempty(lts) || (burst_dur[r] = mean(lts) * 1000 / new_fs)
        burst_rate[r] = length(lts) / (n / new_fs)
        amps = burst_amplitudes(mask, env)
        isempty(amps) || (burst_amp[r] = mean(amps))
        its = getStateIntervalTimes(G, [n]; threshold_Gamma = gamma_thresh)[bs]
        isempty(its) || (burst_interval[r] = mean(its) * 1000 / new_fs)
    end

    stats = hcat(moment_stats(burst_dur), moment_stats(burst_rate),
                 moment_stats(burst_amp), moment_stats(burst_interval))
    return (; stats, stat_rows = (:mean, :std, :skewness, :kurtosis),
            stat_cols = (:duration_ms, :rate_per_s, :amplitude, :interval_ms),
            burst_dur, burst_rate, burst_amp, burst_interval, corr_vals, burst_state,
            burst_fo, n_states, collapsed, failed, failure_reason, burst_mask, Gamma = Gammas, hmm = hmms, envelope = envs,
            fs = Float64(new_fs), T = Tcat, regions = regs)
end
