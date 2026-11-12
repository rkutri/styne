"""Synthetic observations for the fixed-variance spatial experiment."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc
from styne.gp import GaussianProcess
from styne.statistics import MaternCovariance2D
from styne.utility.grid import Grid


@dataclass(frozen=True)
class Scenario:
    """Generating covariance of one smoothness and the start of its chains."""

    smoothness: float
    lengthScale: float
    lengthStart: float
    sigmaStart: float = 0.85


defaultScenarios = {
    "smooth": Scenario(2.5, 0.1, 0.12),
    "rough": Scenario(1.5, 0.05, 0.06),
}


def generate_inputs(settings, count):
    """Sobol sites, counts and the generating function of each smoothness.

    As in the preprint, each smoothness draws from its own generator with the
    data seed, so both share the sites and the white noise of the truth.
    The first N sites and counts of a longer draw are those of a draw of N.
    """
    arrays, records = {}, {}
    axis = (np.arange(settings.displayResolution) + 0.5) / settings.displayResolution
    gridX, gridY = np.meshgrid(axis, axis, indexing="ij")
    display = np.column_stack((gridX.ravel(), gridY.ravel()))
    for name in settings.scenarios:
        scenario = defaultScenarios[name]
        rng = np.random.default_rng(settings.dataSeed)
        sites = qmc.Sobol(d=2, scramble=True, seed=rng).random(count)
        truthGP = GaussianProcess.dna(MaternCovariance2D(
            scenario.lengthScale, scenario.smoothness, settings.variance),
            q=settings.truthResolution, d=2)
        coefficient = rng.standard_normal(truthGP.parameterDimension)
        siteEta = settings.intercept + np.asarray(truthGP.evaluate(coefficient,
                                                                   Grid(sites)))
        counts = rng.poisson(np.exp(siteEta)).astype(float)
        arrays.update({name + "-sites": sites, name + "-counts": counts,
                       name + "-siteEta": siteEta,
                       name + "-generatingCoefficient": coefficient,
                       name + "-displayEta": settings.intercept + np.asarray(
                           truthGP.evaluate(coefficient, Grid(display)))})
        records[name] = {"smoothness": scenario.smoothness,
                         "lengthScale": scenario.lengthScale,
                         "standardDeviation": float(np.sqrt(settings.variance))}
    arrays["display"] = display
    return arrays, records
