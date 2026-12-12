# Coming from MATLAB


| MATLAB | Julia |
|---|---|
| `hmmmar.m`, `hmmmar_init.m`, `initGamma_random.m` | `hmmmar`, `initGamma_random` (`src/train.jl`) |
| `hmmtrain.m` | `hmmtrain!` |
| `hsinference.m`, `fb_Gamma_inference.m` | `hsinference`, `forward_backward` |
| `obsinit.m`, `obsupdate.m`, `updateW.m`, `updateOmega.m`, `obslike.m` | `src/gaussian_observations.jl` |
| `hmmhsinit.m`, `hsupdate.m` | `src/markov_chain.jl` |
| `evalfreeenergy.m`, `hmmfe.m` | `freeenergy`, `hmmfe` |
| `hmmdecode.m` | `hmmdecode` |
| `simhmmmar.m` | `simhmm`, `simhmmmar` |
| `utils/analysis/*`, `padGamma.m` | `src/state_statistics.jl` |
| `embeddata.m`, `highdim_pca.m`, `standardisedata.m` | `src/preprocessing.jl` |
| `downsampledata.m`, `getactivestates.m` | `downsampledata`, `dropstates!` |

The model and priors follow the toolbox: Gaussian prior N(0, (range/2)²) on
each state mean, Wishart (full) or Gamma (diagonal) priors on the precision
with shape `ndim - 0.9` and rate set from the data range, and Dirichlet
priors on the transition matrix with `DirichletDiag` on the diagonal.

Known differences from the MATLAB code:

- The E-step uses exp(E[log P]) without renormalising the rows, which is the
  exact variational update. The MATLAB code renormalises `hmm.P` first. The
  reported `hmm.P` is renormalised, as in MATLAB.
- The free energy keeps every constant (for example the `d log 2` term of the
  Wishart expected log-determinant), so its value differs from MATLAB's by a
  constant, but it is exact and never increases during training.
- Initialisation keeps the best of the `initrep` short runs and continues
  training it, rather than restarting from its state time course.
