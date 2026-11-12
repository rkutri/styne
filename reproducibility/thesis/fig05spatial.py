"""Figure 5.2. Spatial Poisson counts, DART reconstruction and mixing."""
import numpy as np

from reproducibility.thesis.chapter4 import runtime
from reproducibility.thesis.chapter5 import figures, sglmm
from styne.utility.postprocessing import integrated_autocorrelation


# Root steps from the acceptance calibration used for the published chains.
methods = ("cholesky-mala", "dna-mala", "mlda", "mlda-tempered", "dart", "dart-mixture")
calibrated = {
    "cholesky-mala": .07498942093324559, "dna-mala": .07498942093324559,
    "mlda": .07498942093324559, "mlda-tempered": .08816830667755711,
    "dart": .08816830667755711, "dart-mixture": (.08816830667755711,) * 4,
}


def iat(series):
    """The IAT of one read-out series, infinite for a series that never moves.

    The estimator gives a constant series the IAT one, which would credit a
    stuck chain with an effective sample per iteration.
    """
    series = np.asarray(series, dtype=float)
    if series.size < 2 or np.ptp(series) == 0.0:
        return np.inf
    return float(integrated_autocorrelation(series))

def iat_per_location(readouts):
    readouts = np.asarray(readouts, dtype=float)
    return np.array([iat(readouts[:, index]) for index in range(readouts.shape[1])])


def run(output, plt, settings=sglmm.Settings()):
    inputs = sglmm.generate_inputs(settings)
    backend = runtime.jax_backend()
    problem = sglmm.Problem(settings, inputs, backend.name)
    reader = sglmm.Problem(settings, inputs)
    arrays = dict(display=inputs["display"], locations=inputs["locations"],
                  truth=inputs["displayEta"], sites=inputs["sites"])
    draws = []
    for method in methods:
        steps = {("stepSizes" if method == "dart-mixture" else "stepSize"): calibrated[method]}
        sampler = sglmm.build_sampler(problem, method, steps, settings)
        warm = sampler.compiled_trajectory(settings.chunk, thinning=settings.chunk)
        sample = sampler.compiled_trajectory(settings.chunk, thinning=settings.thinning,
                                             readout=problem.readout(method))
        seed = 20261121 if method in ("mlda-tempered", "dart-mixture") else 20261007
        iats = []
        for rep in range(settings.replications):
            print(method, rep + 1, flush=True)
            rng = runtime.random_state(backend, *sglmm.chain_entropy(seed, method, rep))
            position = problem.start(method)
            for first in range(0, settings.burnin, settings.chunk):
                length = min(settings.chunk, settings.burnin - first)
                advance = warm if length == settings.chunk else sampler.compiled_trajectory(length, thinning=length)
                trajectory = advance(position, rng)
                position, rng = trajectory.final, trajectory.rng
            readouts = np.empty((settings.samples, settings.iatLocations))
            for start in range(0, settings.samples, settings.chunk):
                length = min(settings.chunk, settings.samples - start)
                advance = sample if length == settings.chunk else sampler.compiled_trajectory(
                    length, thinning=settings.thinning, readout=problem.readout(method))
                trajectory = advance(position, rng)
                position, rng = trajectory.final, trajectory.rng
                readouts[start:start + length] = np.asarray(trajectory.readouts)
                if method == "dart":
                    draws.append(reader.display_eta(method, np.asarray(trajectory.coordinates)))
            iats.append(iat_per_location(readouts))
            del readouts
        arrays["iat-" + method] = np.stack(iats)
    values = np.concatenate(draws)
    lower, upper = np.quantile(values, [.025, .975], axis=0, method="linear")
    reconstruction = dict(mean=values.mean(axis=0), lower=lower, upper=upper)
    metadata = {"methods": methods, "summaries": {
        method: {"chains": range(settings.replications)} for method in methods}}
    return figures.spatial_figure(arrays, metadata, reconstruction,
                                 output / "sglmm-matched-tempering", plt)
