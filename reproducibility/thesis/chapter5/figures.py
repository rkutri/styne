"""Numerical figures for the spatial count and diffusion experiments."""
import numpy as np

from reproducibility.thesis.chapter4 import style

methods = style.methods
smoothnessStyles = {"smooth": {"line": "-", "label": r"$\nu = 5/2$"},
                    "rough": {"line": "--", "label": r"$\nu = 3/2$"}}


def ess_summaries(arrays, metadata):
    """Compute ESS per 1000 transitions before taking spatial summaries."""
    result = {}
    for name in metadata["methods"]:
        iat = arrays["iat-" + name]
        chains = metadata["summaries"][name]["chains"]
        if iat.shape != (len(chains), len(arrays["locations"])):
            raise ValueError("Unexpected chain/location dimensions.")
        if not np.all(np.isfinite(iat)) or np.any(iat <= 0):
            raise ValueError("The saved IATs must be finite and positive.")
        ess = 1000 / iat
        summaries = {"best": ess.max(axis=1), "average": ess.mean(axis=1),
                     "worst": ess.min(axis=1)}
        result[name] = {
            key: {"chains": values.tolist(), "mean": float(values.mean()),
                  "minimum": float(values.min()), "maximum": float(values.max())}
            for key, values in summaries.items()
        }
    return result


def spatial_figure(arrays, metadata, reconstruction, stem, plt):
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    summaries = ess_summaries(arrays, metadata)
    figure = plt.figure(figsize=style.figure_size(1.0, 0.65), layout="constrained")
    grid = figure.add_gridspec(1, 2, width_ratios=(1.15, 1.0), wspace=0.03)
    axis = figure.add_subplot(grid[0])
    display = arrays["display"]
    colour = methods["dart"]["colour"]
    axis.fill_between(display, reconstruction["lower"], reconstruction["upper"],
                      color=colour, alpha=style.credibleBandAlpha, linewidth=0)
    axis.plot(display, reconstruction["mean"], color=colour, linewidth=1.3)
    axis.plot(display, arrays["truth"], color="black", linewidth=1, zorder=3)
    low, high = axis.get_ylim()
    axis.plot(arrays["sites"], np.full_like(arrays["sites"], low),
              color="0.4", marker="|", linestyle="none", markersize=4,
              markeredgewidth=0.6, clip_on=False)
    axis.set(xlim=(0, 1), ylim=(low, high), xlabel=r"$s$",
             ylabel=r"linear predictor $\eta(s)$")
    axis.set_xticks([0, 0.5, 1])
    style.light_grid(axis)
    axis.legend(
        [Line2D([], [], color="black", linewidth=1),
         (Patch(facecolor=colour, alpha=style.credibleBandAlpha, linewidth=0),
          Line2D([], [], color=colour, linewidth=1.3)),
         Line2D([], [], color="0.4", marker="|", linestyle="none")],
        ["truth", "DART posterior mean", "observation sites"],
        loc="lower left", bbox_to_anchor=(-0.03, 1.01), borderaxespad=0,
        handlelength=1.7, labelspacing=0.3)

    mixing = figure.add_subplot(grid[1])
    categories = (("best", 0.24, 1.0), ("average", 0.0, 0.25),
                  ("worst", -0.24, 0.0))
    order = metadata["methods"]
    for row, name in enumerate(order):
        y = len(order) - 1 - row
        colour = methods[name]["colour"]
        for key, offset, fill_alpha in categories:
            values = np.array(summaries[name][key]["chains"])
            mixing.boxplot(
                [values], positions=[y + offset], widths=0.17,
                orientation="horizontal", patch_artist=True, manage_ticks=False,
                whis=1.5, showfliers=True,
                boxprops={"facecolor": to_rgba(colour, fill_alpha), "edgecolor": colour,
                          "linewidth": 0.85},
                medianprops={"color": "black", "linewidth": 1.0},
                whiskerprops={"color": colour, "linewidth": 0.8},
                capprops={"color": colour, "linewidth": 0.8},
                flierprops={"marker": ".", "markersize": 3,
                            "markerfacecolor": colour, "markeredgecolor": colour})
    mixing.set_yticks(range(len(order)))
    mixing.set_yticklabels([methods[name]["label"].replace(
        "DART (mixture)", "mixture DART") for name in reversed(order)])
    mixing.tick_params(axis="y", length=0)
    mixing.set_ylim(-0.55, len(order) - 0.45)
    mixing.set_xscale("log")
    mixing.set_xlim(0.8, 45)
    mixing.set_xticks([1, 10])
    mixing.set_xticklabels(["1", "10"])
    mixing.set_xlabel("ESS per 1000 transitions")
    style.light_grid(mixing, which="x")
    handles = [Patch(facecolor=to_rgba("0.4", fill_alpha), edgecolor="0.3",
                     linewidth=0.85) for _, _, fill_alpha in categories]
    mixing.legend(handles, ["Best location", "Average", "Worst location"],
                  loc="lower left", bbox_to_anchor=(-0.03, 1.01),
                  borderaxespad=0, handlelength=2.2, handleheight=1.2,
                  labelspacing=0.3)
    return style.save(figure, stem)


def slope_triangle(axis, left, right, lower, power, *, upper_left=False):
    """A reference slope in the logarithmic time coordinates, not a fit."""
    upper = lower * (right / left) ** power
    if upper_left:
        vertices = ([left, left, right, left], [lower, upper, upper, lower])
        label_x, offset, alignment = left, -3, "right"
    else:
        vertices = ([left, right, right, left], [lower, lower, upper, lower])
        label_x, offset, alignment = right, 3, "left"
    axis.plot(*vertices,
              color="0.35", linewidth=0.7, zorder=1)
    axis.annotate(str(power), (label_x, np.sqrt(lower * upper)), xytext=(offset, 0),
                  textcoords="offset points", ha=alignment, va="center",
                  fontsize=style.smallPoints, color="0.3")

def dna_cost_figure(arrays, metadata, stem, plt):
    from matplotlib import ticker
    from matplotlib.lines import Line2D

    if metadata.get("missing"):
        raise ValueError("This figure requires the complete saved cost bundle.")
    figure, (timing, memory) = plt.subplots(
        1, 2, sharex=True, figsize=style.figure_size(1.0, 0.55),
        layout="constrained")
    colours = style.representationColours
    scenarios = {"smooth": ("o", r"$\nu=5/2$"), "rough": ("s", r"$\nu=3/2$")}
    handles, labels = [], []
    for representation in ("dna", "cholesky"):
        for scenario, (marker, label) in scenarios.items():
            if representation == "cholesky" and scenario == "rough":
                continue
            key = f"{scenario}-{representation}"
            observations = arrays[key + "-observations"]
            median = arrays[key + "-medianSeconds"] * 1000
            lower = arrays[key + "-lowerQuartileSeconds"] * 1000
            upper = arrays[key + "-upperQuartileSeconds"] * 1000
            colour = colours[representation]
            line = "-" if scenario == "smooth" else "--"
            timing.errorbar(
                observations, median, yerr=np.vstack((median - lower, upper - median)),
                color=colour, marker=marker, markersize=3.4, linewidth=1.2,
                linestyle=line, capsize=2.0, elinewidth=0.8, capthick=0.8,
            )
            memory.plot(
                observations, arrays[key + "-processPeakBytes"] / 1_000_000,
                color=colour, marker=marker, markersize=3.4, linewidth=0.9,
                linestyle=line, markeredgewidth=0.8,
            )
            handles.append(Line2D([], [], color=colour, marker=marker,
                                  markersize=3.4, linewidth=1.2, linestyle=line))
            labels.append(("DNA" if representation == "dna" else "Cholesky")
                          + ", " + label)
    for axis in (timing, memory):
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlim(12, 11000)
        axis.set_xlabel(r"observations $N$")
        style.light_grid(axis)
    largest_time = max(arrays[f"{scenario}-{representation}-upperQuartileSeconds"].max()
                       for scenario in scenarios for representation in colours) * 1000
    timing.set_ylim(0.008, max(2500, 1.3 * largest_time))
    timing.set_xticks([16, 256, 8192])
    timing.set_xticklabels(["16", "256", "8192"])
    timing.set_ylabel("time per candidate (ms)")
    timing.set_yticks([0.01, 0.1, 1, 10, 100, 1000])
    timing.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
    memory.set_ylim(200, 2000)
    memory.set_yticks([200, 300, 500, 1000, 2000])
    memory.set_yticklabels(["200", "300", "500", "1000", "2000"])
    memory.yaxis.set_minor_formatter(ticker.NullFormatter())
    memory.set_ylabel("peak worker RSS (MB)")
    slope_triangle(timing, 1140, 2280, 150, 3, upper_left=True)
    slope_triangle(timing, 2200, 5200, 8.5, 1)
    order = [0, 1, 2]
    figure.legend([handles[index] for index in order],
                  [labels[index] for index in order],
                  loc="outside upper center", ncol=3,
                  handlelength=2.0, columnspacing=1.6, handletextpad=0.5,
                  labelspacing=0.35)
    return style.save(figure, stem)


def dna_reconstruction_figure(arrays, metadata, stem, plt):
    """Truth, posterior mean and marginal variance of eta for both smoothnesses."""
    scenarios = metadata["scenarios"]
    resolution = metadata["displayResolution"]
    figure, axes = plt.subplots(len(scenarios), 3, squeeze=False, layout="constrained",
                                figsize=style.figure_size(1.0, 0.5))
    figure.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0)
    etaValues = [np.asarray(arrays[name + key]) for name in scenarios
                 for key in ("-truth", "-mean") if name + key in arrays]
    centre = metadata["intercept"]
    halfRange = max(np.max(np.abs(values - centre)) for values in etaValues)
    varianceValues = [np.square(arrays[name + "-sd"]) for name in scenarios
                      if name + "-sd" in arrays]
    varianceMaximum = max((float(values.max()) for values in varianceValues), default=1.0)
    images = {}
    for row, name in enumerate(scenarios):
        for column, (key, title) in enumerate((("-truth", "truth"),
                                               ("-mean", "posterior mean"),
                                               ("-sd", "marginal variance"))):
            axis = axes[row, column]
            axis.set_aspect("equal")
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            if row == 0:
                axis.set_title(title, fontsize=style.basePoints)
            if name + key in arrays:
                field = np.asarray(arrays[name + key]).reshape(resolution, resolution).T
                if key == "-sd":
                    field = np.square(field)
                options = {"cmap": style.quiet_greys(), "vmin": 0.0, "vmax": varianceMaximum} \
                    if key == "-sd" else {"cmap": style.palettes["signed"], "vmin": centre - halfRange,
                                          "vmax": centre + halfRange}
                images[key == "-sd"] = axis.imshow(
                    field, origin="lower", extent=(0.0, 1.0, 0.0, 1.0),
                    interpolation="nearest", **options)
            else:
                axis.text(0.5, 0.5, "not completed", ha="center", va="center",
                          fontsize=style.smallPoints - 1, color="0.4")
            axis.set_xticks([0.0, 0.5, 1.0] if row == len(scenarios) - 1 else [])
            axis.set_yticks([0.0, 0.5, 1.0] if column == 0 else [])
            if column == 0:
                axis.set_ylabel(smoothnessStyles[name]["label"])
    if False in images:
        options = dict(style.colourbar, location="left")
        bar = figure.colorbar(images[False], ax=axes, **options)
        bar.set_label(r"$\eta$")
    if True in images:
        bar = figure.colorbar(images[True], ax=axes, **style.colourbar)
        bar.set_label(r"posterior marginal variance of $\eta$")
    return style.save(figure, stem)


def diffusion_figure(data, stem, plt):
    figure = plt.figure(figsize=style.figure_size(1.0, 0.63), layout="constrained")
    grid = figure.add_gridspec(2, 3, width_ratios=(4.0, 1.0, 1.0), wspace=0.06, hspace=0.08)
    main = figure.add_subplot(grid[:, 0])
    position = np.asarray(data["position"])
    truth = np.asarray(data["truth"])
    panels = [(main, "dart-L5", "dart", r"DART ($L=5$)")]
    for cell, name, method, label in (
        ((0, 1), "pcn", "pcn", "pCN"),
        ((0, 2), "mlda-L5", "mlda", "MLDA\n" + r"$L=5$"),
        ((1, 1), "tempered-mlda-L5", "mlda-tempered", "tempered MLDA\n" + r"$L=5$"),
        ((1, 2), "dart-mixture-L120", "dart-mixture", "mixture DART\n" + r"$L=120$"),
    ):
        panels.append((figure.add_subplot(grid[cell], sharey=main), name, method, label))
    for axis, name, method, label in panels:
        curve = data["methods"][name]
        axis.fill_between(curve.get("band_position", curve["position"]),
                          curve["lower"], curve["upper"],
                          color=style.methods[method]["colour"],
                          alpha=style.credibleBandAlpha, linewidth=0)
        axis.plot(curve["position"], curve["mean"], color=style.methods[method]["colour"],
                  linewidth=1.3 if axis is main else 1.0)
        axis.plot(position, truth, color="black", linestyle="--", linewidth=0.85,
                  zorder=3)
        axis.set(xlim=(0, 1), ylim=(0.45, 2.5), title=label)
        axis.set_xticks([0, 0.5, 1])
        axis.set_yticks([0.6, 1.2, 1.8, 2.4])
        style.light_grid(axis, which="y")
        if axis is not main:
            axis.tick_params(axis="y", labelleft=False, length=0)
    main.set(xlabel=r"spatial position $s$", ylabel="diffusion coefficient")
    locations = np.asarray(data["measurement_locations"])
    main.plot(locations, np.zeros_like(locations), transform=main.get_xaxis_transform(),
              color="0.4", marker="|", linestyle="none", markersize=4,
              markeredgewidth=0.6, clip_on=False, zorder=5)
    for axis, *_ in panels[1:3]:
        axis.tick_params(axis="x", labelbottom=False)
    for axis, *_ in panels[3:]:
        axis.set_xlabel(r"$s$")
    return style.save(figure, stem)


def efficiency_figure(rows, stem, plt):
    methods = (
        ("pcn", "pcn", "pCN"),
        ("mlda-L5", "mlda", r"MLDA ($L=5$)"),
        ("tempered-mlda-L5", "mlda-tempered", r"Tempered MLDA ($L=5$)"),
        ("dart-L5", "dart", r"DART ($L=5$)"),
        ("dart-L120", "dart", r"DART ($L=120$)"),
        ("dart-mixture-L120", "dart-mixture", r"DART (mixture, $L=120$)"),
    )
    chart, axes = plt.subplots(1, 2, figsize=style.figure_size(1, .72),
                               sharey=True, layout="constrained")
    for index, (name, method, _) in enumerate(methods):
        row = rows[name]
        colour = style.methods[method]["colour"]
        rates = (np.asarray(row["perChainESSPer1000"]) / 10,
                 np.asarray(row["perChainESSPerSecond"]))
        for ax, values in zip(axes, rates):
            assert values.ndim == 1 and len(values) > 0 and np.all(np.isfinite(values) & (values > 0))
            ax.boxplot([values], positions=[index], orientation="horizontal", widths=.42,
                       patch_artist=True, manage_ticks=False, whis=(0, 100), showfliers=False,
                       boxprops=dict(facecolor=colour, edgecolor=colour, alpha=.28),
                       medianprops=dict(color=colour), whiskerprops=dict(color=colour),
                       capprops=dict(color=colour))
    axes[0].set_yticks(range(len(methods)), [label for _, _, label in methods], fontsize=8)
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    axes[0].set_xscale("log")
    style.compact_ticks(axes[0], which="x")
    axes[1].set_xlim(left=0)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        style.light_grid(ax, which="x")
    axes[0].set_xlabel("ESS per 100 transitions", fontsize=9)
    axes[1].set_xlabel("ESS per second", fontsize=9)
    return style.save(chart, stem)
