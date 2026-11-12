"""Figures 4.4–4.8. Fixed-step multimodal experiments and surrogate fidelity."""
import numpy as np

from reproducibility.thesis.chapter4 import chains, design, fidelity_figure, mode_figures
from reproducibility.thesis.chapter4 import new2dsamplers, runtime, samplers, targets


mode_seed = 202611052771
fidelity_seed = 7110220270
burnin = 15_000
samples = 50_000
chunk_size = 5000
replications = 200

# Public experiment parameters from the final runs.
mode_settings = {'radius4': {'beta': 0.35,
             'dimension': 2,
             'gamma': 0.025,
             'largestCentreDistance': 8.0,
             'largestDeviation': 0.45,
             'malaStep': 0.71,
             'mixtureBetas': [0.048, 0.11, 0.3, 0.84],
             'mixtureGammas': [0.00025, 0.0025000000000000005, 0.025, 0.25],
             'mixtureTemperings': [0.25, 0.5, 0.75, 1.0],
             'mixtureWidths': [63.24555320336759, 20.0, 6.324555320336758, 2.0],
             'mrwStep': 2.0,
             'multilevelBeta': 0.5,
             'multilevelBurnin': [5, 2],
             'multilevelGammas': [0.025, 0.0025],
             'target': 'ring-radius4'},
 'unequal': {'beta': 0.3,
             'dimension': 2,
             'gamma': 0.013223140495867768,
             'largestCentreDistance': 15.556349186104045,
             'largestDeviation': 1.4832396974191326,
             'malaStep': 0.57,
             'mixtureBetas': [0.044, 0.088, 0.24, 0.71],
             'mixtureGammas': [0.0001322314049586777,
                               0.001322314049586777,
                               0.013223140495867768,
                               0.1322314049586777],
             'mixtureTemperings': [0.25, 0.5, 0.75, 1.0],
             'mixtureWidths': [86.96263565463043, 27.5, 8.696263565463044, 2.75],
             'mrwStep': 2.75,
             'multilevelBeta': 0.42,
             'multilevelBurnin': [5, 2],
             'multilevelGammas': [0.013223140495867768, 0.0013223140495867767],
             'target': 'four-component'}}
mode_steps = {"radius4": 2.0, "unequal": 2.75}
mode_streams = {'radius4/dart': 42,
 'radius4/dart-mixture': 43,
 'radius4/dart-multilevel': 44,
 'radius4/mrw': 40,
 'unequal/dart': 37,
 'unequal/dart-mixture': 38,
 'unequal/dart-multilevel': 39,
 'unequal/mrw': 35}
fidelity_settings = {'beta': 0.35,
 'dimension': 2,
 'gamma': 0.04,
 'largestCentreDistance': 8.0,
 'largestDeviation': 0.6324555320336759,
 'malaStep': None,
 'mixtureBetas': [0.053, 0.11, 0.3, 0.84],
 'mixtureGammas': [0.0004, 0.004, 0.04, 0.4],
 'mixtureTemperings': [0.25, 0.5, 0.75, 1.0],
 'mixtureWidths': [50.0, 15.811388300841898, 5.0, 1.5811388300841895],
 'mrwStep': 1.5811388300841898,
 'multilevelBeta': 0.5,
 'multilevelBurnin': [5, 2],
 'multilevelGammas': [0.04, 0.004],
 'target': 'trimodal'}
fidelity_cells = (
    ('A-exact-dart', 'exact', 1.0, 'dart', 0),
    ('A-exact-dart-mixture', 'exact', 1.0, 'dart-mixture', 1),
    ('A-weight-a0.75-dart', 'weight', 0.75, 'dart', 3),
    ('A-weight-a0.75-dart-mixture', 'weight', 0.75, 'dart-mixture', 4),
    ('A-weight-a0.5-dart', 'weight', 0.5, 'dart', 6),
    ('A-weight-a0.5-dart-mixture', 'weight', 0.5, 'dart-mixture', 7),
    ('A-weight-a0.25-dart', 'weight', 0.25, 'dart', 9),
    ('A-weight-a0.25-dart-mixture', 'weight', 0.25, 'dart-mixture', 10),
    ('A-shape-a0.75-dart', 'shape', 0.75, 'dart', 13),
    ('A-shape-a0.75-dart-mixture', 'shape', 0.75, 'dart-mixture', 14),
    ('A-shape-a0.5-dart', 'shape', 0.5, 'dart', 16),
    ('A-shape-a0.5-dart-mixture', 'shape', 0.5, 'dart-mixture', 17),
    ('A-shape-a0.25-dart', 'shape', 0.25, 'dart', 19),
    ('A-shape-a0.25-dart-mixture', 'shape', 0.25, 'dart-mixture', 20),
    ('A-shift-a0.75-dart', 'shift', 0.75, 'dart', 23),
    ('A-shift-a0.75-dart-mixture', 'shift', 0.75, 'dart-mixture', 24),
    ('A-shift-a0.5-dart', 'shift', 0.5, 'dart', 26),
    ('A-shift-a0.5-dart-mixture', 'shift', 0.5, 'dart-mixture', 27),
    ('A-shift-a0.25-dart', 'shift', 0.25, 'dart', 29),
    ('A-shift-a0.25-dart-mixture', 'shift', 0.25, 'dart-mixture', 30),
)
fidelity_steps = {"dart": 1.7, "dart-mixture": (2.4, 1.7, 1.4, 1.2)}


def run_modes(output, plt, figure, count=replications):
    name = "radius4" if figure in ("4.4", "4.5") else "unequal"
    density = targets.ring_radius4().density if name == "radius4" else targets.published_four_component().density
    initial = design.starts["ring" if name == "radius4" else "four-component"]
    setting = design.MultimodalSetting(**mode_settings[name])
    step = mode_steps[name]
    backend = runtime.jax_backend()
    draw_samples = figure in ("4.4", "4.6")
    windows, probabilities = {}, {}
    for method in mode_figures.METHODS:
        if method == "mrw":
            sampler = samplers.mrw(density, step, backend)
        else:
            root = [step] * len(setting.mixtureGammas) if method == "dart-mixture" else step
            sampler = new2dsamplers.build_dart(density, density, density, setting, method, root, backend)
        runners = {}
        probabilities[method] = []
        for rep in range(1 if draw_samples else count):
            rng = runtime.random_state(backend, mode_seed, 31, mode_streams[f"{name}/{method}"], rep)
            states = chains.trajectory(sampler, backend, initial, rng, burnin,
                                       chunk_size if draw_samples else samples, chunk_size, runners)
            if draw_samples:
                windows[method] = states[burnin:burnin + 5000]
            else:
                probabilities[method].append(density.responsibilities(states[burnin:]).mean(axis=0))
    stem = ("ring-radius4" if name == "radius4" else name) + "-fixed-root-"
    if draw_samples:
        definition = dict(weights=density.weights, centres=density.centres, covariances=density.covariances)
        return mode_figures.samples(name, definition, windows, output / (stem + "samples"), plt)
    return mode_figures.weights_figure(name, density.weights, probabilities, output / (stem + "probabilities"), plt)


def fidelity_quantiles(count=replications):
    backend = runtime.jax_backend()
    target = targets.trimodal().density
    initial = design.starts["trimodal"]
    setting = design.MultimodalSetting(**fidelity_settings)
    quantiles = {}
    for cell, defect, value, method, stream in fidelity_cells:
        fine = target if defect == "exact" else targets.isolated_fidelity(defect, value)
        sampler = new2dsamplers.build_dart(target, fine, fine, setting, method, fidelity_steps[method], backend)
        runners, errors, rates = {}, [], []
        print(cell, flush=True)
        for rep in range(count):
            rng = runtime.random_state(backend, fidelity_seed, 31, stream, rep)
            states = chains.trajectory(sampler, backend, initial, rng, burnin, samples, chunk_size, runners)
            weights = target.responsibilities(states[burnin:]).mean(axis=0)
            labels = target.neighbourhood_labels(states, design.neighbourhoodRadius)
            changes, _ = chains.mode_changes(labels, burnin)
            errors.append(np.mean(np.abs(weights - target.weights)))
            rates.append(changes / samples)
        quantiles[cell] = {"meanComponentError": np.quantile(errors, [.25, .5, .75]),
                           "modeChangesPerTargetEvaluation": np.quantile(rates, [.25, .5, .75])}
    return quantiles


def run(output, plt, figure):
    if figure == "4.8":
        return fidelity_figure.fidelity(fidelity_quantiles(), output / "fidelity-isolated", plt)
    return run_modes(output, plt, figure)
