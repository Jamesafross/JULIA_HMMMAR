"""
    HMMMAR

A Julia port of the OHBA HMM-MAR MATLAB toolbox
(https://github.com/OHBA-analysis/HMM-MAR): hidden Markov models whose
states have Gaussian observation models, estimated by variational Bayes.

It covers the Gaussian observation model (`order = 0` in the MATLAB toolbox)
with covariance types `:full`, `:diag`, `:sharedfull` and `:shareddiag`,
time-delay embedding (TDE-HMM) with optional PCA, and a beta-burst detection
pipeline. See `hmmmar`, `hmmdecode`, `hmm_burst_detect_and_stats` and the README.
"""
module HMMMAR

using LinearAlgebra
using Random
using Statistics
using SpecialFunctions: digamma, loggamma

export HMMOptions, HMM, GaussianState, WishartPosterior, GammaPosterior
export hmmmar, hmmdecode, hmmfe
export simhmm, simhmmmar, initGamma_random
export getFractionalOccupancy, getStateLifeTimes, getSwitchingRate
export getMean, getFuncConn, getTransProbs, vpath_from_gamma
export getStateIntervalTimes, padGamma, embeddata
export downsampledata, cwt_morlet, cwt_frequencies, band_envelope
export hmm_burst_detect_and_stats

include("options.jl")          # HMMOptions and checking them
include("kl_divergences.jl")   # special functions and KL divergences
include("types.jl")            # the HMM and its posterior distributions
include("preprocessing.jl")    # segments, standardising, embedding, PCA
include("forward_backward.jl") # forward-backward and Viterbi for one segment
include("gaussian_observations.jl") # Gaussian observation model
include("markov_chain.jl")     # transition matrix and initial-state probabilities
include("train.jl")            # variational Bayes training (hmmmar)
include("decode.jl")           # hmmdecode
include("simulate.jl")         # simulating data from an HMM
include("state_statistics.jl") # fractional occupancy, life times, etc.
include("bursts.jl")           # beta-burst detection pipeline

end # module
