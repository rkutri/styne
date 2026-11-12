"""Plots for the Chapter 4 experiments."""
import numpy as np

from reproducibility.thesis.chapter4 import design, style, targets

ringOrder = np.array([1, 0, 7, 6, 5, 4, 3, 2])


def label(method):
    return style.methods[method]["label"]

def mixture_contours(axis, density, bounds, levels=(0.03, 0.2, 0.6)):
    lower, upper = bounds
    x = np.linspace(lower[0], upper[0], 220)
    y = np.linspace(lower[1], upper[1], 220)
    xx, yy = np.meshgrid(x, y)
    values = np.exp(density.log_density(np.stack([xx, yy], axis=-1)))
    axis.contour(xx, yy, values, levels=[values.max() * level for level in levels],
                 colors="#9A9A9A", linewidths=0.65)

def bounds_of(densities):
    centres = np.concatenate([density.centres for density in densities])
    spread = max(np.sqrt(np.linalg.eigvalsh(density.covariances).max())
                 for density in densities)
    return centres.min(axis=0) - 4.0 * spread, centres.max(axis=0) + 4.0 * spread

def square(axis, bounds):
    lower, upper = bounds
    axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
    axis.set_xticks([])
    axis.set_yticks([])

def ratio(summary, stem, plt, triangle=True):
    """Median absolute error of both estimators, with interquartile bars.

    Each error compares a root's estimate with the exact log ratio of its own
    pair, the current state and the root's terminal state. The axes name only
    the absolute log-ratio error, and the caption explains the medians and
    interquartile ranges. The lower panel carries a small reference triangle
    of rate 1/2 and no fitted line.
    """
    figure, (upper, lower) = plt.subplots(
        2, 1, figsize=style.figure_size(1.0, 0.72), layout="constrained")
    markers = ("o", "s", "^", "D")
    lines = ("-", "--", "-.", ":")
    rows = summary["rows"]
    dimensions = sorted({row["dimension"] for row in rows if row["slice"] == "lower"})
    for name in ("gaussian", "importance"):
        colour = style.estimators[name]["colour"]
        cells = sorted((row for row in rows if row["slice"] == "upper"),
                       key=lambda row: row["gamma"])
        plot_errors(upper, [row["gamma"] for row in cells],
                    [row["errors"][name] for row in cells], colour,
                    markers[0], lines[0], style.estimators[name]["label"])
        for index, dimension in enumerate(dimensions):
            cells = sorted((row for row in rows if row["slice"] == "lower"
                            and row["dimension"] == dimension),
                           key=lambda row: row["samples"])
            plot_errors(lower, [row["samples"] for row in cells],
                        [row["errors"][name] for row in cells], colour,
                        markers[index], lines[index],
                        f"{style.estimators[name]['label']}, $d={dimension}$")
    if triangle:
        rate_triangle(lower, [row for row in rows if row["slice"] == "lower"])
    upper.set(xscale="log", yscale="log", xlabel=r"Localisation $\gamma$",
              ylabel=r"$|\widehat{L}-L|$", title=r"Roots started at $x=0$")
    lower.set(xscale="log", yscale="log", xlabel=r"States after burn-in $\tilde{n}$",
              ylabel=r"$|\widehat{L}-L|$")
    for axis in (upper, lower):
        style.light_grid(axis)
        axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=style.smallPoints,
                    handlelength=2.0)
    return style.save(figure, stem)

def rate_triangle(axis, rows, rate=0.5, label=r"$1/2$"):
    """A small slope triangle of the Monte Carlo rate, below the lower curves.

    Its horizontal leg spans one decade ending at the second largest count,
    and its height is ``rate`` decades, so the hypotenuse has slope -rate.
    """
    counts = sorted({row["samples"] for row in rows})
    if len(counts) < 2:
        return
    right = counts[-2]
    left = right / 10.0
    # Place the descending edge close to, but below, every interquartile bar
    # in its span. Rescale each lower endpoint to the triangle's left edge.
    floors = [entry["lower"] * (row["samples"] / left) ** rate
              for row in rows if left <= row["samples"] <= right
              for entry in row["errors"].values() if entry is not None]
    if not floors:
        return
    top = 0.75 * min(floors)
    bottom = top / 10.0 ** rate
    colour = "#555555"
    axis.plot([left, left, right, left], [top, bottom, bottom, top], color=colour,
              linewidth=0.8, solid_joinstyle="miter")
    axis.text(right * 1.12, np.sqrt(top * bottom), label, ha="left", va="center",
              fontsize=style.smallPoints, color=colour)

def plot_errors(axis, positions, summaries, colour, marker, line, text):
    present = [(position, entry) for position, entry in zip(positions, summaries)
               if entry is not None]
    if not present:
        return
    x = np.array([position for position, _ in present], dtype=float)
    median = np.array([entry["median"] for _, entry in present])
    lower = median - np.array([entry["lower"] for _, entry in present])
    upper = np.array([entry["upper"] for _, entry in present]) - median
    axis.errorbar(x, median, yerr=np.vstack([lower, upper]), color=colour,
                  marker=marker, linestyle=line, markersize=4.0, capsize=2.0,
                  alpha=0.85, label=text)

def local_density(density, gamma, tempering, values):
    """The localised surrogate density at zero on a display grid."""
    logValues = tempering * density.log_density(values[:, None]) \
        - 0.5 * gamma * values ** 2
    weights = np.exp(logValues - logValues.max())
    return weights / np.trapezoid(weights, values)

def bimodal(summary, settings, stem, plt):
    """Traces of one representative chain and the densities beside them."""
    methods = design.multimodalMethods
    figure = plt.figure(figsize=style.figure_size(1.0, 0.68), layout="constrained")
    grid = figure.add_gridspec(len(methods), 4, width_ratios=[4.8, 1.0, 4.8, 1.0])
    for column, name in enumerate(("moderate", "harder")):
        density = targets.named(name).density
        setting = settings[name]
        limit = 0.8 * density.largest_centre_distance() * 1.0 + 1.0
        values = np.linspace(-limit, limit, 400)
        target = np.exp(density.log_density(values[:, None]))
        for row, method in enumerate(methods):
            traceAxis = figure.add_subplot(grid[row, 2 * column])
            densityAxis = figure.add_subplot(grid[row, 2 * column + 1],
                                             sharey=traceAxis)
            entry = summary["representative"].get(f"{name}|1|{method}")
            if entry is not None:
                trace = np.asarray(entry["trace"])
                traceAxis.plot(np.arange(1, len(trace) + 1), trace,
                               color=style.methods[method]["colour"], linewidth=0.55)
            else:
                traceAxis.text(0.5, 0.5, "Pending", ha="center", va="center",
                               transform=traceAxis.transAxes)
            for centre in density.centres[:, 0]:
                traceAxis.axhline(centre, color="#B0B0B0", linewidth=0.5)
            traceAxis.set(ylim=(-limit, limit), yticks=[])
            if column == 0:
                traceAxis.set_ylabel(label(method), rotation=0, ha="right",
                                     va="center", fontsize=style.smallPoints)
            if row == 0:
                traceAxis.set_title(name.capitalize())
            if row == len(methods) - 1:
                traceAxis.set_xlabel("Transition after burn-in")
            else:
                traceAxis.set_xticks([])
            densityAxis.plot(target, values, color="#777777", linewidth=0.7)
            levels = {"dart": [design.tempering],
                      "dart-multilevel": list(design.multilevelTempering)}
            for tempering in levels.get(method, []):
                densityAxis.plot(local_density(density, setting.gamma, tempering,
                                               values), values,
                                 color=style.methods[method]["colour"],
                                 linewidth=0.65)
            densityAxis.set_xticks([])
            densityAxis.set_yticks([])
            densityAxis.spines["left"].set_visible(False)
    return style.save(figure, stem)

def coloured_box(axis, values, position, method, width):
    colour = style.methods[method]["colour"]
    box = axis.boxplot(
        [values], positions=[position], widths=width, patch_artist=True, whis=1.5,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 2.5, "markerfacecolor": colour,
                    "markeredgecolor": colour},
        medianprops={"color": "#111111", "linewidth": 0.8})
    for patch in box["boxes"]:
        patch.set(facecolor=colour, edgecolor=colour, alpha=0.45)
    for key in ("whiskers", "caps"):
        for line in box[key]:
            line.set(color=colour, linewidth=0.7)

def logistic_figure(summary, stem, plt):
    """ESS per transition and acceptance along gamma/L, and running-mean errors."""
    from matplotlib.lines import Line2D
    figure = plt.figure(figsize=style.figure_size(1.0, 0.98), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.08, h_pad=0.08)
    grid = figure.add_gridspec(3, 2, height_ratios=(1.12, 1, 0.08))
    efficiency = figure.add_subplot(grid[0, :])
    running = figure.add_subplot(grid[1, 0])
    acceptance = figure.add_subplot(grid[1, 1])
    meanLegend = figure.add_subplot(grid[2, :])
    meanLegend.set_axis_off()
    rows = summary["sweep"]
    dimensions = sorted({row["dimension"] for row in rows})
    # Match the preprint's plasma range, extending it across all five dimensions.
    dimensionColours = dict(zip(dimensions, plt.get_cmap(style.palettes["dimension"])(
        np.linspace(0.0, 0.8, len(dimensions)))))
    linewidth = 1.3
    for dimension in dimensions:
        colour = dimensionColours[dimension]
        dart = sorted((row for row in rows if row["dimension"] == dimension
                       and row["method"] == "dart"), key=lambda row: row["gammaOverL"])
        x = [row["gammaOverL"] for row in dart]
        for axis, metric in ((efficiency, "essPerTransition"),
                             (acceptance, "acceptance")):
            axis.plot(x, [row[metric] for row in dart], color=colour, marker="o",
                      markersize=3.5, linewidth=linewidth, zorder=3)
            for method in ("mala", "dart-mixture", "dart-hessian"):
                if axis is acceptance and method == "mala":
                    continue
                baseline = next((row for row in rows if row["dimension"] == dimension
                                 and row["method"] == method), None)
                if baseline is None:
                    continue
                # Keep dimension colours while giving the sweep visual priority.
                axis.axhline(baseline[metric], color=colour, alpha=0.55,
                             linestyle=style.methods[method]["line"],
                             linewidth=1.4, zorder=2)
    efficiency.set(xscale="log", yscale="log", xlabel=r"Localisation $\gamma/L$",
                   ylabel="ESS / transition")
    acceptance.set(xscale="log", ylim=(0.0, 1.03), xlabel=r"Localisation $\gamma/L$",
                   ylabel="Acceptance")
    for axis in (efficiency, acceptance):
        style.light_grid(axis)
        style.decade_ticks(axis, "x")
    if rows:
        style.compact_ticks(efficiency, "y")
    curves = summary.get("runningMean")
    if curves is not None:
        steps = np.asarray(curves["iterations"])
        for method in ("dart", "dart-hessian", "dart-mixture", "mala", "mrw", "mlda"):
            if method not in curves["methods"]:
                continue
            spec = style.methods[method]
            running.plot(steps, curves["methods"][method]["meanError"],
                         color=spec["colour"], linestyle=spec["line"],
                         linewidth=linewidth, label=spec["label"])
        handles, labels = running.get_legend_handles_labels()
        meanLegend.legend(handles, labels, loc="center", ncol=len(handles),
                          fontsize=style.smallPoints, handlelength=1.6, columnspacing=1.2)
    else:
        running.text(0.5, 0.5, "Pending", ha="center", va="center",
                     transform=running.transAxes)
    running.set(xscale="log", yscale="log", xlabel="Transitions from prior start",
                ylabel=r"Mean $L^1$ error per coordinate")
    style.light_grid(running)
    efficiency.legend(handles=[Line2D([], [], color=dimensionColours[dimension],
                                      marker="o", linewidth=1.7, label=f"$d={dimension}$")
                               for dimension in dimensions],
                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
                      fontsize=style.smallPoints, handlelength=1.4, columnspacing=0.8)
    methodHandles = [
        Line2D([], [], color="#333333", linewidth=1.7, label="DART"),
        Line2D([], [], color="#333333", alpha=0.55, linestyle=":",
               label="DART (mixture)")]
    hasHessian = any(row["method"] == "dart-hessian" for row in rows)
    if hasHessian:
        methodHandles.insert(1, Line2D(
            [], [], color="#333333", alpha=0.55, linestyle="-.",
            linewidth=1.7, label=label("dart-hessian")))
    acceptance.legend(handles=methodHandles, loc="lower right", fontsize=style.smallPoints,
                      handlelength=1.8, borderpad=0.15, frameon=True,
                      facecolor="white", framealpha=0.96, edgecolor="none")
    return style.save(figure, stem)
