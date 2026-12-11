# Beta-burst detection with a time-delay embedded HMM, one region at a time.
# Julia version of the MATLAB function hmm_burst_detect_and_stats.
#
# Usage (from the repository root):
#
#   julia --project=scripts -t auto scripts/beta_bursts.jl DATAFILE FS [VARIABLE]
#
#   DATAFILE  .mat, .npy, .npz, .csv, .tsv or .txt with regions × time data
#   FS        sampling frequency in Hz (optional for .mat/.npz files that
#             contain a variable called fs, Fs, srate or sampling_freq)
#   VARIABLE  name of the variable to use in a .mat/.npz file (optional:
#             by default the largest numeric matrix is used)
#
# Or edit the settings below and run it with no arguments. `-t auto` fits
# regions in parallel. First time only: julia --project=scripts -e 'using Pkg; Pkg.instantiate()'

using HMMMAR
using MAT, NPZ
using DelimitedFiles, Statistics, Printf

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_FILE     = get(ARGS, 1, "data.mat")
SAMPLING_FREQ = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : nothing  # Hz; nothing = read from file
VARIABLE      = get(ARGS, 3, nothing)   # variable inside a .mat/.npz file
TRANSPOSE     = :auto     # :auto (time is the longer dimension), true or false
REGIONS       = :all      # :all, or e.g. 1:10

NEW_FS        = 100       # downsample to this rate (Hz)
TRIAL_LENGTH  = 4         # dummy trial length (s) for local variance normalisation
LAGS          = 11        # embedded lags -LAGS:LAGS (3 to 11 is sensible)
N_STATES      = 3
DIRICHLET_DIAG = 10
GAMMA_THRESH  = 2 / 3
BETA_BAND     = (13, 30)  # Hz
SEED          = 1

OUTPUT_PREFIX = splitext(DATA_FILE)[1] * "_bursts"

# ----------------------------------------------------------------------------
# Reading the data
# ----------------------------------------------------------------------------
const FS_NAMES = ("fs", "Fs", "FS", "srate", "sampling_freq", "sampling_frequency", "fsample")

isnumarray(v) = v isa AbstractArray{<:Real} && length(v) > 1

describe(v) = v isa AbstractArray ? "$(join(size(v), " × ")) $(eltype(v))" : string(typeof(v))

"""Pick the data matrix and sampling frequency out of a dictionary of variables."""
function from_variables(vars::AbstractDict, variable)
    println("Variables in the file:")
    for (k, v) in sort(collect(vars); by = first)
        println("  ", rpad(k, 24), describe(v))
    end
    if variable === nothing
        candidates = [(k, v) for (k, v) in vars if isnumarray(v)]
        isempty(candidates) && error("no numeric array found in the file")
        variable, _ = candidates[argmax([length(v) for (_, v) in candidates])]
        println("Using the largest numeric array, '$variable'. Pass a variable name as the ",
                "third argument to choose another.")
    end
    haskey(vars, variable) || error("variable '$variable' not found; variables are: $(collect(keys(vars)))")
    data = vars[variable]
    data isa AbstractVector && (data = reshape(data, 1, :))
    if !(data isa AbstractMatrix)
        error("'$variable' is $(describe(data)); the pipeline needs a 2-D regions × time matrix. ",
              "If it is epoched (regions × time × trials), concatenate the trials first, ",
              "e.g. in MATLAB: data = reshape(data, size(data, 1), []).")
    end
    fs = nothing
    for name in FS_NAMES
        if haskey(vars, name) && vars[name] isa Union{Real, AbstractArray{<:Real}} && length(vars[name]) == 1
            fs = Float64(only(vars[name]))
            println("Sampling frequency read from variable '$name': $fs Hz")
            break
        end
    end
    return Matrix{Float64}(data), fs
end

"""
    read_data(path; variable = nothing) -> (data, fs)

Read a regions × time matrix from .mat (v5–v7.3), .npz, .npy, .csv, .tsv or
.txt. Returns the matrix and the sampling frequency if the file stores one
(otherwise `nothing`).
"""
function read_data(path::AbstractString; variable = nothing)
    isfile(path) || error("file not found: $path")
    ext = lowercase(splitext(path)[2])
    if ext == ".mat"
        return from_variables(matread(path), variable)
    elseif ext == ".npz"
        return from_variables(npzread(path), variable)
    elseif ext == ".npy"
        data = npzread(path)
        data isa AbstractVector && (data = reshape(data, 1, :))
        return Matrix{Float64}(data), nothing
    elseif ext in (".csv", ".tsv", ".txt")
        delim = ext == ".csv" ? ',' : ext == ".tsv" ? '\t' : ' '
        data = ext == ".txt" ? readdlm(path, Float64) : readdlm(path, delim, Float64)
        return Matrix{Float64}(data), nothing
    else
        error("unsupported file type '$ext' (use .mat, .npz, .npy, .csv, .tsv or .txt)")
    end
end

function orient(data::AbstractMatrix, transpose_setting)
    t = transpose_setting === :auto ? size(data, 1) > size(data, 2) : transpose_setting
    if t
        println("Transposing data from $(size(data)) to regions × time.")
        return permutedims(data)
    end
    return data
end

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
function main()
    data, fs_file = read_data(DATA_FILE; variable = VARIABLE)
    data = orient(data, TRANSPOSE)
    fs = SAMPLING_FREQ === nothing ? fs_file : SAMPLING_FREQ
    fs === nothing && error("sampling frequency not found in the file; pass it as the second argument")
    regions = REGIONS === :all ? axes(data, 1) : REGIONS
    @printf("%d regions × %d samples at %g Hz (%.1f s); %d thread(s)\n",
            size(data, 1), size(data, 2), fs, size(data, 2) / fs, Threads.nthreads())
    size(data, 2) / fs < 10 && @warn "Less than 10 s of data: check the sampling frequency and orientation"

    res = hmm_burst_detect_and_stats(data, fs; new_fs = NEW_FS, trial_length = TRIAL_LENGTH,
                                     lags = LAGS, K = N_STATES, DirichletDiag = DIRICHLET_DIAG,
                                     gamma_thresh = GAMMA_THRESH, band = BETA_BAND,
                                     regions, seed = SEED, verbose = true)

    println("\nPer region:")
    @printf("%8s %8s %8s %10s %12s %10s %10s\n", "region", "states", "burst k", "corr", "dur (ms)", "rate (/s)", "in burst")
    for r in eachindex(res.regions)
        @printf("%8d %8d %8d %10.3f %12.1f %10.3f %9.1f%%\n", res.regions[r], res.n_states[r],
                res.burst_state[r], res.corr_vals[r], res.burst_dur[r], res.burst_rate[r],
                100 * res.burst_fo[r])
    end
    nc = count(res.collapsed)
    nc > 0 && println("\n$nc region(s) collapsed to a single state and are left out of the summary.")

    println("\nAcross regions:")
    @printf("%-10s %14s %14s %14s %14s\n", "", "duration(ms)", "rate(/s)", "amplitude", "interval(ms)")
    for (i, name) in enumerate(res.stat_rows)
        @printf("%-10s %14.4g %14.4g %14.4g %14.4g\n", name, res.stats[i, :]...)
    end

    # Per-region table and summary statistics as CSV
    header = ["region" "burst_state" "corr_with_envelope" "duration_ms" "rate_per_s" "amplitude" "interval_ms" "fraction_in_burst" "n_states" "collapsed"]
    rows = hcat(res.regions, res.burst_state, res.corr_vals, res.burst_dur, res.burst_rate,
                res.burst_amp, res.burst_interval, res.burst_fo, res.n_states, Int.(res.collapsed))
    writedlm(OUTPUT_PREFIX * "_regions.csv", vcat(header, rows), ',')
    writedlm(OUTPUT_PREFIX * "_stats.csv",
             vcat(["statistic" "duration_ms" "rate_per_s" "amplitude" "interval_ms"],
                  hcat(collect(string.(res.stat_rows)), res.stats)), ',')

    # Everything, including state time courses, for MATLAB or Python
    out = Dict{String, Any}(
        "stats" => res.stats, "burst_dur" => res.burst_dur, "burst_rate" => res.burst_rate,
        "burst_amp" => res.burst_amp, "burst_interval" => res.burst_interval,
        "corr_vals" => res.corr_vals, "burst_state" => res.burst_state,
        "burst_fo" => res.burst_fo, "n_states" => res.n_states, "collapsed" => Int.(res.collapsed),
        "burst_mask" => Matrix{Float64}(res.burst_mask), "envelope" => res.envelope,
        "fs" => res.fs, "T" => res.T, "regions" => collect(res.regions),
        "Gamma" => [res.Gamma[r] for r in eachindex(res.Gamma)])
    matwrite(OUTPUT_PREFIX * ".mat", out)
    println("\nSaved $(OUTPUT_PREFIX)_regions.csv, $(OUTPUT_PREFIX)_stats.csv and $(OUTPUT_PREFIX).mat")
    return res
end

res = main()
