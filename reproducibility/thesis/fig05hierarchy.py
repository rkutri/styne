"""Figure 5.4. Posterior fields with a fixed Matérn variance."""
import numpy as np

from reproducibility.thesis.chapter5 import figures, hierarchy, spatial_data


def run(output, plt, settings=hierarchy.Settings()):
    inputs, _ = spatial_data.generate_inputs(settings, settings.observations)
    arrays = {}
    for name in settings.scenarios:
        problem = hierarchy.Problem(settings, name, inputs, settings.resolution[name])
        total = np.zeros(len(inputs["display"]))
        square = np.zeros_like(total)
        count = 0
        for rep in range(settings.replications):
            print(name, rep + 1, flush=True)
            sampler = hierarchy.HierarchicalSampler(
                problem, hierarchy.rootSteps[name], settings.covarianceVariance)
            driver = hierarchy.HierarchicalWarmup(
                sampler, settings.covarianceAcceptance, settings.adaptationOffset, settings.adaptationDecay)
            rng = np.random.default_rng(hierarchy.chain_entropy(20261106, name, rep))
            state = driver.initial_state(problem.start(hierarchy.start_entropy(20261106, name, rep)))
            for _ in range(settings.burnin):
                state, _, rng = driver.step(state, rng)
            sampler = driver.freeze(state)
            position = state.chainState.parameter
            for start in range(0, settings.samples, settings.chunk):
                current = sampler.initial_state(position)
                for step in range(min(settings.chunk, settings.samples - start)):
                    current, _, rng = sampler.step(current, rng)
                    if (start + step + 1) % settings.drawThinning == 0:
                        # The published report projected float32 saved draws in float64.
                        coordinate = current.parameter.coordinate.astype(settings.drawPrecision).astype(float)
                        field = problem.eta(coordinate, problem.display)
                        total += field
                        square += field ** 2
                        count += 1
                position = current.parameter
        arrays[name + "-truth"] = inputs[name + "-displayEta"]
        mean = total / count
        arrays[name + "-mean"] = mean
        arrays[name + "-sd"] = np.sqrt(np.maximum(square / count - mean ** 2, 0.0))
    metadata = dict(scenarios=settings.scenarios, displayResolution=settings.displayResolution,
                    intercept=settings.intercept)
    return figures.dna_reconstruction_figure(arrays, metadata, output / "dna-fixed-variance", plt)
