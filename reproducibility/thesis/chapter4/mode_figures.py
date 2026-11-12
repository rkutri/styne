"""Sample windows and component weights for the ring and unequal mixtures."""
import numpy as np
from matplotlib.patches import Patch

from reproducibility.thesis.chapter4 import figures, style, targets

METHODS = ("mrw", "dart", "dart-mixture", "dart-multilevel")


def samples(target, definition, windows, stem, plt):
    density = targets.GaussianMixtureTarget(**definition)
    bounds = figures.bounds_of([density])
    chart, axes = plt.subplots(1, 4, figsize=style.figure_size(1, .33),
                               layout="constrained")
    for ax, method in zip(axes, METHODS):
        states = windows[method]
        figures.mixture_contours(ax, density, bounds)
        ax.scatter(*states.T, s=.75, alpha=.15, rasterized=True,
                   color=style.methods[method]["colour"], zorder=1)
        figures.square(ax, bounds)
        ax.set_title(figures.label(method), fontsize=style.smallPoints)
        if target == "unequal" and method == "mrw":
            for number, centre in enumerate(density.centres, 1):
                ax.annotate(str(number), centre, xytext=(8, 9),
                            textcoords="offset points", fontsize=7)
    return style.save(chart, stem)


def weights_figure(target, weights, probabilities, stem, plt):
    order = figures.ringOrder if target == "radius4" else np.arange(4)
    labels = np.arange(1, len(order) + 1)
    # Final thesis positions, in PDF points at the inclusion width.
    chart = plt.figure(figsize=style.figure_size(1, .49))
    w, h = chart.get_size_inches() * 72
    left, width = (42.23636, 340.09824) if target == "radius4" else (32.77591, 349.55869)
    ax = chart.add_axes((left / w, 31.5004 / h, width / w, 126.64651 / h))
    for index, method in enumerate(METHODS):
        values = np.asarray(probabilities[method])[:, order]
        if target == "radius4":
            values -= weights[order]
        colour = style.methods[method]["colour"]
        for label, value in zip(labels, values.T):
            figures.coloured_box(ax, value, label + (index - 1.5)*.155,
                                 method, width=.13)
    if target == "radius4":
        ax.axhline(0, zorder=3, **style.reference)
    else:
        ax.hlines(weights[order], labels-.43, labels+.43, zorder=3, **style.reference)
    ax.set_xlim(.5, len(order) + .5)
    ax.set_xticks(labels, [str(label) for label in labels])
    ax.set_xlabel("Mode, clockwise from the top" if target == "radius4" else "Mode")
    ax.set_ylabel(r"Estimated weight minus $1/8$" if target == "radius4"
                  else "Estimated weight")
    style.light_grid(ax, which="y")

    for method, anchor in zip(METHODS, (.045, .22, .41, .70)):
        colour = style.methods[method]["colour"]
        patch = Patch(facecolor=colour, edgecolor=colour, alpha=.45)
        chart.legend([patch], [figures.label(method)], fontsize=8, handlelength=1.3,
                              loc="center left", borderaxespad=0, borderpad=0,
                              bbox_to_anchor=((left + anchor * width) / w, 173.34 / h))
    return style.save(chart, stem)
