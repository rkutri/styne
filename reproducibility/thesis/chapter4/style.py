"""Shared typography, method identities and plotting roles for thesis figures.

Figures are drawn at the inclusion width with the thesis fonts through
LuaLaTeX, so no label shrinks when the thesis includes them. Where LuaLaTeX
or the Libertinus fonts are missing, the same layout is drawn with
Matplotlib's own serif fonts and the report records that renderer.
"""
import os
import shutil
from pathlib import Path

import numpy as np

textWidthPoints = 386.77486
texPointsPerInch = 72.27
basePoints = 9.5
smallPoints = 8.5

methods = {
    "dart": {"colour": "#0072B2", "marker": "o", "line": "-", "label": "DART"},
    "dart-hessian": {"colour": "#7B3294", "marker": "s", "line": "-.",
                     "label": "DART (Hessian)"},
    "dart-mixture": {"colour": "#228B22", "marker": "d", "line": ":",
                     "label": "DART (mixture)"},
    "dart-multilevel": {"colour": "#003F5C", "marker": "P", "line": (0, (5, 1.5)),
                        "label": "DART (multilevel)"},
    "mrw": {"colour": "#666666", "marker": "s", "line": ":", "label": "MRW"},
    "mala": {"colour": "#D55E00", "marker": "^", "line": "--", "label": "MALA"},
    "mlda": {"colour": "#CC79A7", "marker": "*", "line": (0, (5, 1.2, 1, 1.2)),
             "label": "MLDA"},
}
estimators = {
    "gaussian": {"colour": methods["dart"]["colour"], "label": "G"},
    "importance": {"colour": "#333333", "label": "IS"},
}
dimensionColours = {2: "#984EA3", 4: "#228B22", 8: "#D55E00", 16: "#0072B2",
                    32: "#8C564B", 64: "#0072B2", 128: "#8C564B"}
libertinusPreamble = (
    r"\pdfvariable suppressoptionalinfo \numexpr 1+2+4+8+16+32+64+128+512\relax"
    r"\usepackage{fontspec}"
    r"\usepackage{unicode-math}"
    r"\setmainfont{Libertinus Serif}"
    r"\setmathfont{Libertinus Math}"
)


# Shared semantic roles: colour encodes a method only in method comparisons.
methods.update({
    "cholesky-mala": {"colour": "#8C564B", "marker": "v", "line": "--", "label": "Cholesky-MALA"},
    "dna-mala": dict(methods["mala"], label="DNA-MALA"),
    "mlda-tempered": {"colour": "#9B4F96", "marker": "x", "line": "--", "label": "tempered MLDA"},
    "pcn": dict(methods["mrw"], label="pCN"),
})
methods["dart-mixture-paired"] = dict(methods["dart-mixture"])
methods["dart-mixture-narrow"] = dict(methods["dart-mixture"], colour="#88A9AC", marker="D", label=r"DART (mixture, $\tau = 0.75$)")
methods["dart-mixture-weaker"] = dict(methods["dart-mixture"], colour="#009E73", marker="P", label="DART (mixture, weaker)")
palettes = {"positive": "viridis", "signed": "RdBu_r", "dimension": "plasma"}
representationColours = {"dna": "#0072B2", "cholesky": "#D55E00"}
credibleBandAlpha = 0.18
reference = {"color": "#555555", "linestyle": "--", "linewidth": 0.8}
colourbar = {"location": "right", "shrink": 0.85, "aspect": 24, "pad": 0.02}
legendAbove = {"loc": "lower left", "bbox_to_anchor": (0.0, 1.01),
               "borderaxespad": 0.0, "handlelength": 1.8,
               "columnspacing": 1.1, "handletextpad": 0.5}


def quiet_greys():
    """Uncertainty is deliberately quieter than signed or positive values."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "quietGreys", colormaps["Greys"](np.linspace(0.02, 0.62, 128)))


def thesis_fonts_available() -> bool:
    return shutil.which("lualatex") is not None and shutil.which("kpsewhich") is not None


def settings():
    """Common rcParams; the compatibility .mplstyle is generated from these."""
    return {
        "font.family": "serif", "font.size": basePoints,
        "axes.labelsize": basePoints, "axes.titlesize": basePoints,
        "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.facecolor": "white",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "xtick.labelsize": smallPoints, "ytick.labelsize": smallPoints,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.fontsize": smallPoints, "legend.frameon": False,
        "legend.handlelength": 2.2, "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.3, "lines.markersize": 4.0,
        "grid.linewidth": 0.5, "grid.alpha": 0.25, "grid.color": "#B8B8B8",
        "errorbar.capsize": 2.5, "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "legend.loc": "best", "axes.grid": False,
    }


def activate(cache=None):
    """Configure Matplotlib and return pyplot and the renderer's name."""
    import matplotlib
    thesis = thesis_fonts_available()
    if thesis:
        if cache is not None:
            Path(cache).mkdir(parents=True, exist_ok=True)
            os.environ["TEXMFVAR"] = str(cache)
            os.environ["TEXMFCACHE"] = str(cache)
        # A fixed epoch keeps the wall-clock date out of the PDF.
        os.environ["SOURCE_DATE_EPOCH"] = "0"
        matplotlib.use("pgf", force=True)
    else:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    configuration = settings()
    if thesis:
        configuration.update({"pgf.texsystem": "lualatex", "pgf.rcfonts": False,
                         "pgf.preamble": libertinusPreamble})
    else:
        configuration.update({"font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})
    plt.rcParams.update(configuration)
    return plt, ("lualatex-libertinus" if thesis else "matplotlib-fallback")


def figure_size(fraction=1.0, aspect=0.62):
    width = fraction * textWidthPoints / texPointsPerInch
    return width, width * aspect


def light_grid(axis, which="both"):
    axis.grid(True, which="major", axis=which, zorder=0)
    axis.set_axisbelow(True)


def decade_ticks(axis, which="x"):
    from matplotlib import ticker
    target = axis.xaxis if which == "x" else axis.yaxis
    target.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
    target.set_major_formatter(ticker.FuncFormatter(
        lambda value, _: r"$10^{%d}$" % round(np.log10(value))))
    target.set_minor_locator(ticker.LogLocator(
        base=10.0, subs=tuple(np.arange(2, 10) / 1.0), numticks=60))
    target.set_minor_formatter(ticker.NullFormatter())


def compact_ticks(axis, which="y", wide=2.5):
    """Label 1, 2 and 5 within each decade, decades only over a wide range."""
    from matplotlib import ticker
    target = axis.xaxis if which == "x" else axis.yaxis
    low, high = axis.get_ylim() if which == "y" else axis.get_xlim()
    decades = abs(np.log10(max(high, 1e-300)) - np.log10(max(low, 1e-300)))
    chosen = (1.0, 2.0, 5.0) if decades <= wide else (1.0,)
    target.set_major_locator(ticker.LogLocator(base=10.0, subs=chosen, numticks=14))
    target.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    target.set_minor_locator(ticker.LogLocator(
        base=10.0, subs=tuple(np.arange(2, 10) / 1.0), numticks=60))
    target.set_minor_formatter(ticker.NullFormatter())


def content_overflow(figure):
    figure.draw_without_rendering()
    box = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = figure.get_size_inches()
    return {"left": float(-box.x0 * texPointsPerInch),
            "right": float((box.x1 - width) * texPointsPerInch),
            "bottom": float(-box.y0 * texPointsPerInch),
            "top": float((box.y1 - height) * texPointsPerInch)}


def save(figure, stem, dpi=220):
    """A vector PDF and a PNG preview, refusing labels cut off at the edge."""
    import matplotlib.pyplot as plt
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        width = figure.get_size_inches()[0] * texPointsPerInch
        if width > textWidthPoints + 0.05:
            raise ValueError("Figure is wider than the thesis text.")
        overflow = {side: value for side, value in content_overflow(figure).items()
                    if value > 0.25}
        if overflow:
            raise ValueError("Figure content falls outside the page: "
                             + repr(overflow))
        outputs = []
        for suffix, arguments in ((".pdf", {}), (".png", {"dpi": dpi})):
            path = stem.with_suffix(suffix)
            figure.savefig(path, **arguments)
            outputs.append(str(path))
        return outputs
    finally:
        plt.close(figure)


def mplstyle_text():
    """Compatibility file for older renderers, with no independent defaults."""
    configuration = {"pgf.texsystem": "lualatex", "pgf.rcfonts": False,
                     "pgf.preamble": libertinusPreamble, **settings()}
    # Hex colours in .mplstyle omit #, which otherwise starts a comment.
    def value(item):
        if isinstance(item, str):
            return item.removeprefix("#")
        return str(item)
    return ("# Generated by figures/thesis_style.py; edit the shared module.\n"
            + "\n".join(f"{key}: {value(item)}" for key, item in configuration.items())
            + "\n")
