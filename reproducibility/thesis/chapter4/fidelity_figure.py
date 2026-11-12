"""Surrogate fidelity at the published defect levels."""
import numpy as np
from matplotlib.lines import Line2D

from reproducibility.thesis.chapter4 import figures, style, targets

METHODS = ("dart", "dart-mixture")
DEFECTS = ("weight", "shape", "shift")
FIDELITIES = (1., .75, .5, .25)


def fidelity(quantiles, stem, plt):
    # This experiment used the earlier, 11-point figure style.
    with plt.rc_context({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11}):
        return plot(quantiles, stem, plt)


def plot(quantiles, stem, plt):
    figure = plt.figure(figsize=style.figure_size(1., .9), layout="constrained")
    grid = figure.add_gridspec(3, 1, height_ratios=(.7, 1.8, .35))
    contour_grid = grid[0].subgridspec(1, 4, wspace=0)
    densities = [targets.trimodal().density] + [targets.isolated_fidelity(d, .25) for d in DEFECTS]
    bounds = figures.bounds_of(densities)
    highlighted_modes = (None, 2, 1, 0)
    top_axes = []
    for index, (name, density, highlighted) in enumerate(zip(
            ("Exact", "Weight", "Shape", "Shift"), densities, highlighted_modes)):
        axis = figure.add_subplot(contour_grid[0, index])
        figures.mixture_contours(axis, density, bounds)
        if highlighted is not None:
            lower, upper = bounds
            xx, yy = np.meshgrid(np.linspace(lower[0], upper[0], 220),
                                 np.linspace(lower[1], upper[1], 220))
            points = np.stack([xx, yy], axis=-1)
            values = np.exp(density.log_density(points))
            component = density.responsibilities(points).argmax(axis=-1)
            coloured_values = np.ma.masked_where(component != highlighted, values)
            axis.contour(xx, yy, coloured_values,
                         levels=values.max() * np.array([.03, .2, .6]),
                         colors="#C56A19", linewidths=.85)
        figures.square(axis, bounds)
        for spine in axis.spines.values():
            spine.set_visible(False)
        fidelity_label = "$a=1$" if index == 0 else "$a=0.25$"
        axis.set_title(name + "\n" + fidelity_label, fontsize=9, linespacing=1.25)
        top_axes.append(axis)

    figure.get_layout_engine().set(h_pad=.08, w_pad=.035)
    bottom_grid = grid[1].subgridspec(1, 2)
    data_axes = []
    for column, (key, label) in enumerate((
            ("meanComponentError", "Mean component error"),
            ("modeChangesPerTargetEvaluation", "Mode changes per iteration"))):
        axis = figure.add_subplot(bottom_grid[0, column])
        for group, defect in enumerate(DEFECTS):
            positions = np.arange(4) + 5 * group
            for method in METHODS:
                cells = [f"A-exact-{method}" if a == 1 else f"A-{defect}-a{a:g}-{method}"
                         for a in FIDELITIES]
                low, median, high = np.asarray([quantiles[cell][key] for cell in cells]).T
                method_style = style.methods[method]
                axis.errorbar(positions, median, yerr=[median - low, high - median],
                              color=method_style["colour"], marker=method_style["marker"],
                              markersize=3, capsize=1.5, linewidth=.8,
                              label=figures.label(method) if group == 0 else None)
        axis.set_xticks([i + group * 5 for group in range(3) for i in range(4)],
                       [f"{a:g}" for _ in DEFECTS for a in FIDELITIES], rotation=60, fontsize=8)
        axis.set(ylabel=label, ylim=(0, None))
        group_axis = axis.secondary_xaxis(-.20)
        group_axis.set_xticks([1.5, 6.5, 11.5], ["Weight", "Shape", "Shift"])
        group_axis.tick_params(length=0, labelsize=9, pad=0)
        group_axis.spines["bottom"].set_visible(False)
        group_axis.set_xlabel("Surrogate fidelity $a$", fontsize=10, labelpad=5)
        style.light_grid(axis, "y")
        data_axes.append(axis)

    data_axes[1].set_ylim(.015, .06)

    legend_axis = figure.add_subplot(grid[2])
    legend_axis.axis("off")
    legend_axis.legend(*data_axes[0].get_legend_handles_labels(), loc="center", ncol=2, fontsize=8)
    figure.draw_without_rendering()
    for left_axis, right_axis in zip(top_axes, top_axes[1:]):
        left, right = left_axis.get_position(), right_axis.get_position()
        x = (left.x1 + right.x0) / 2
        figure.add_artist(Line2D([x, x], [left.y0, left.y1], transform=figure.transFigure,
                                 color="#B8B8B8", linewidth=.55))
    return style.save(figure, stem)
