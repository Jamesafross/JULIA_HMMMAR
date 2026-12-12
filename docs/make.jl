# Builds the HMMMAR.jl documentation with Documenter.jl.
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
#   julia --project=docs docs/make.jl
#
# The site is written to docs/build (open docs/build/index.html). On GitHub,
# the Documentation workflow builds it and pushes it to the gh-pages branch.

using Documenter
using HMMMAR

makedocs(
    sitename = "HMMMAR.jl",
    modules  = [HMMMAR],
    format   = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link  = "main",
    ),
    pages = [
        "Home"                    => "index.md",
        "Getting started"         => "getting_started.md",
        "Time-delay embedded HMM" => "tde.md",
        "Beta-burst pipeline"     => "bursts.md",
        "Options"                 => "options.md",
        "Coming from MATLAB"      => "matlab.md",
        "API reference"           => "api.md",
        "Internals"               => "internals.md",
    ],
    # every exported name must appear in the docs
    checkdocs = :exports,
)

deploydocs(
    repo      = "github.com/Jamesafross/JULIA_HMMMAR.git",
    devbranch = "main",
    push_preview = false,
)
