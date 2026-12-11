"""
    HMMMAR

A Julia port of the OHBA HMM-MAR MATLAB toolbox
(https://github.com/OHBA-analysis/HMM-MAR): hidden Markov models whose
states have Gaussian observation models, estimated by variational Bayes.

This first version covers the Gaussian observation model (`order = 0` in the
MATLAB toolbox) with covariance types `:full`, `:diag`, `:sharedfull` and
`:shareddiag`. See `hmmmar`, `hmmdecode` and the README.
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

include("options.jl")
include("math.jl")
include("types.jl")
include("data.jl")
include("forwardbackward.jl")
include("gaussian.jl")
include("hidden.jl")
include("train.jl")
include("decode.jl")
include("simulate.jl")
include("analysis.jl")

end # module
