# Dissertation figures

Run the scripts from a checkout of Styne. They generate the observations and
chains with the published seeds, model settings and sampling budgets. The
original plotting code writes the vector PDFs at their dissertation inclusion
width and also saves PNG previews.

Install the locked Python environment and a TeX installation with LuaLaTeX,
Libertinus Serif, Libertinus Math, fontspec and unicode-math. Matplotlib also
uses Poppler or Ghostscript to write the PNG previews.

```sh
uv sync --locked --extra plotting --extra jax
uv run --no-sync python reproducibility/thesis/run.py 4.3
```

Pass one or more figure numbers. Output goes to
`reproducibility/figures/thesis/`. Use `--output PATH` for another directory.
Each run uses one chain at a time with single-threaded numerical libraries.
On Windows and Linux the runner also selects one logical CPU. Several
experiments contain hundreds of long chains and can take days.

| Figure | Experiment | Source |
|---|---|---|
| 4.2 | Normalising-ratio errors | [fig04ratio.py](fig04ratio.py) |
| 4.3 | Bimodal traces | [fig04bimodal.py](fig04bimodal.py) |
| 4.4, 4.5 | Ring samples and mode weights | [fig04multimodal.py](fig04multimodal.py) |
| 4.6, 4.7 | Unequal-mixture samples and mode weights | [fig04multimodal.py](fig04multimodal.py) |
| 4.8 | Surrogate fidelity | [fig04multimodal.py](fig04multimodal.py) |
| 4.9 | Logistic regression | [fig04logistic.py](fig04logistic.py) |
| 5.2 | Spatial Poisson counts and mixing | [fig05spatial.py](fig05spatial.py) |
| 5.3 | Covariance-update timing and memory | [fig05covariancecost.py](fig05covariancecost.py) |
| 5.4 | Hierarchical spatial reconstruction | [fig05hierarchy.py](fig05hierarchy.py) |
| 5.5, 5.6 | Transient diffusion recovery and efficiency | [fig05diffusion.py](fig05diffusion.py) |

To obtain both diffusion figures in one run, select `5.5 5.6`. They use the
same seven replications per method. The script regenerates the three common
starts from the original pCN and MLDA pilots. Their positions are reused in
cyclic order with independent production streams. The recovery plot pools the
actual draws. Its ordinary MLDA panel uses the 32 diagnostic sites.

Figure 5.3 measures elapsed time and peak resident memory in a fresh process
for each covariance experiment. Figure 5.6 measures effective samples per
second on the executing machine. These quantities depend on hardware and
system load. On macOS the memory measurement for Figure 5.3 also requires
`psutil` (use `uv run --with psutil python reproducibility/thesis/run.py 5.3`).

For parameter experiments, edit the corresponding numerical settings in the
linked entry or the model it imports from `chapter4/` or `chapter5/`.
