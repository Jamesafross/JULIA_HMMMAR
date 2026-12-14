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

"""True for a numeric array with more than one value (a candidate data matrix)."""
is_numeric_array(v) = v isa AbstractArray{<:Real} && length(v) > 1

"""Short description of a variable, e.g. `78 × 174000 Float64`."""
describe(v) = v isa AbstractArray ? "$(join(size(v), " × ")) $(eltype(v))" : string(typeof(v))

"""Pick the data matrix and sampling frequency out of a dictionary of variables."""
function from_variables(vars::AbstractDict, variable)
    println("Variables in the file:")
    for (k, v) in sort(collect(vars); by = first)
        println("  ", rpad(k, 24), describe(v))
    end
    if variable === nothing
        candidates = [(k, v) for (k, v) in vars if is_numeric_array(v)]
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

"""
    orient_regions_by_time(data, transpose_setting) -> Matrix

The data as regions × time. With `transpose_setting = :auto` the longer
dimension is taken to be time; `true`/`false` force or skip the transpose.
"""
function orient_regions_by_time(data::AbstractMatrix, transpose_setting)
    needs_transpose = transpose_setting === :auto ? size(data, 1) > size(data, 2) : transpose_setting
    if needs_transpose
        println("Transposing data from $(size(data)) to regions × time.")
        return permutedims(data)
    end
    return data
end

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
"""
Read the data file, run the burst pipeline, print a summary and save the
results as CSV and .mat files next to the data.
"""
function main()
    data, fs_file = read_data(DATA_FILE; variable = VARIABLE)
    data = orient_regions_by_time(data, TRANSPOSE)
    fs = SAMPLING_FREQ === nothing ? fs_file : SAMPLING_FREQ
    fs === nothing && error("sampling frequency not found in the file; pass it as the second argument")
    regions = REGIONS === :all ? axes(data, 1) : REGIONS
    @printf("%d regions × %d samples at %g Hz (%.1f s); %d thread(s)\n",
            size(data, 1), size(data, 2), fs, size(data, 2) / fs, Threads.nthreads())
    size(data, 2) / fs < 10 && @warn "Less than 10 s of data: check the sampling frequency and orientation"

    result = hmm_burst_detect_and_stats(data, fs; new_fs = NEW_FS, trial_length = TRIAL_LENGTH,
                                     lags = LAGS, K = N_STATES, DirichletDiag = DIRICHLET_DIAG,
                                     gamma_thresh = GAMMA_THRESH, band = BETA_BAND,
                                     regions, seed = SEED, verbose = true)

    println("\nPer region:")
    @printf("%8s %8s %8s %10s %12s %10s %10s\n", "region", "states", "burst k", "corr", "dur (ms)", "rate (/s)", "in burst")
    for r in eachindex(result.regions)
        @printf("%8d %8d %8d %10.3f %12.1f %10.3f %9.1f%%\n", result.regions[r], result.n_states[r],
                result.burst_state[r], result.corr_vals[r], result.burst_dur[r], result.burst_rate[r],
                100 * result.burst_fo[r])
    end
    n_collapsed = count(result.collapsed)
    n_collapsed > 0 && println("\n$n_collapsed region(s) collapsed to a single state and are left out of the summary.")

    println("\nAcross regions:")
    @printf("%-10s %14s %14s %14s %14s\n", "", "duration(ms)", "rate(/s)", "amplitude", "interval(ms)")
    for (i, name) in enumerate(result.stat_rows)
        @printf("%-10s %14.4g %14.4g %14.4g %14.4g\n", name, result.stats[i, :]...)
    end

    # Per-region table and summary statistics as CSV
    header = ["region" "burst_state" "corr_with_envelope" "duration_ms" "rate_per_s" "amplitude" "interval_ms" "fraction_in_burst" "n_states" "collapsed"]
    rows = hcat(result.regions, result.burst_state, result.corr_vals, result.burst_dur, result.burst_rate,
                result.burst_amp, result.burst_interval, result.burst_fo, result.n_states, Int.(result.collapsed))
    writedlm(OUTPUT_PREFIX * "_regions.csv", vcat(header, rows), ',')
    writedlm(OUTPUT_PREFIX * "_stats.csv",
             vcat(["statistic" "duration_ms" "rate_per_s" "amplitude" "interval_ms"],
                  hcat(collect(string.(result.stat_rows)), result.stats)), ',')

    # Everything, including state time courses, for MATLAB or Python
    out = Dict{String, Any}(
        "stats" => result.stats, "burst_dur" => result.burst_dur, "burst_rate" => result.burst_rate,
        "burst_amp" => result.burst_amp, "burst_interval" => result.burst_interval,
        "corr_vals" => result.corr_vals, "burst_state" => result.burst_state,
        "burst_fo" => result.burst_fo, "n_states" => result.n_states, "collapsed" => Int.(result.collapsed),
        "burst_mask" => Matrix{Float64}(result.burst_mask), "envelope" => result.envelope,
        "fs" => result.fs, "T" => result.T, "regions" => collect(result.regions),
        "Gamma" => [result.Gamma[r] for r in eachindex(result.Gamma)])
    matwrite(OUTPUT_PREFIX * ".mat", out)
    println("\nSaved $(OUTPUT_PREFIX)_regions.csv, $(OUTPUT_PREFIX)_stats.csv and $(OUTPUT_PREFIX).mat")
    return result
end

result = main()
