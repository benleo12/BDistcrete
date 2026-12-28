# The data of Fig. 4

Fig. 4 compares one mixture of Sherpa, Herwig and Pythia with three models, each trained on one of them. This folder makes its
data. `mixture_vs_single.py` histograms thrust, the baryon count and the ratio of the light to the heavy hemisphere mass at the
default tune and at the independent points of each generator. The mixture is evaluated on the 1.728e7 reserved events of its
training runs, which no network has seen, and each single model on its own reference sample.

The result is in the repository, `analysis/output_g3_G3X9s0N6000/G3X9s0N6000/rate_shape/mixture_vs_single.npz`, so the figure needs
nothing else:

```bash
cd analysis; T=output_g3_G3X9s0N6000/G3X9s0N6000
G3DIR=$T/rate_shape ENV_DIR=$T TAG=G3X9s0 R8_OUT=/tmp python figs_paper.py generators
```

The shading uses 15 independent points of each generator inside the prior ranges, the first ones in the order of the design.

To make the data again, run `mixture_vs_single.sbatch` on Symmetry as its header says. It needs the event samples and network
exports of `docs/DATA.md`. The script reproduced the file of the repository to better than 1e-9 on December 27, 2026.
