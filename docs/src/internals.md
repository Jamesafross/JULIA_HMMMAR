# Internals

Functions that are not exported. You do not need them to use the package,
but they are documented here for anyone reading or changing the code. Call
them as `HMMMAR.name`.

## Memory use during training

Each variational cycle needs a few temporary matrices the size of the
embedded data (time × embedded dimensions), plus the forward-backward
arrays for every segment. `hmmmar` makes these once, with
[`HMMMAR.scratch_buffer`](@ref) and [`HMMMAR.ForwardBackwardWork`](@ref),
and reuses them in every cycle and every initialisation. Before this, about
a third of the fitting time went on allocating and garbage-collecting them
(more with many threads, since garbage collection pauses all threads).
Reusing them does not change any result.

## Reference

```@autodocs
Modules = [HMMMAR]
Public  = false
```
