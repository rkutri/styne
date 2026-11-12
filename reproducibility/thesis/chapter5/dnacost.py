"""The timed covariance candidate-to-Poisson-likelihood operation."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist

from reproducibility.thesis.chapter5.spatial_data import defaultScenarios
from styne.backend import get_backend
from styne.gp import GaussianProcess
from styne.statistics import MaternCovariance2D, PoissonResponse
from styne.statistics.stationary import matern_covariance
from styne.utility.grid import Grid


@dataclass(frozen=True)
class DNACostSettings:
    """Time and process memory of one fresh covariance candidate.

    Every candidate multiplies the generating correlation length and
    standard deviation of its smoothness by one pair of 'candidates', so
    each changes the correlation length. A pass visits all candidates in
    order, the warm-up passes compile and are not timed. The DNA resolution
    of each N and smoothness is the largest that the expected-tail-
    information rule gives over the candidates.
    """

    observations: tuple = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    scenarios: tuple = ("smooth", "rough")
    representations: tuple = ("dna", "cholesky")
    candidates: tuple = (
        (0.80, 1.05), (1.25, 0.90), (0.95, 1.20), (1.10, 0.85),
        (0.75, 0.95), (1.35, 1.10), (0.90, 0.80), (1.15, 1.25),
        (0.85, 1.15), (1.30, 0.95), (1.00, 1.05), (0.78, 0.88),
        (1.20, 1.18), (0.92, 0.92), (1.05, 1.22), (0.82, 1.00),
        (1.28, 0.84), (0.97, 1.12), (1.12, 0.97), (0.76, 1.20),
        (1.33, 1.02), (0.88, 0.86), (1.07, 1.08), (0.84, 0.94),
    )
    passes: int = 3
    warmupPasses: int = 1
    epsilon: float = 0.1
    threshold: float = 1.0
    maxResolution: int = 1024
    relativeNugget: float = 1e-8
    backend: str = "jax"


def candidates(costSettings, hierarchySettings, name):
    """The (correlation length, standard deviation) candidates of a smoothness."""
    scenario = defaultScenarios[name]
    sigma = float(np.sqrt(hierarchySettings.variance))
    return [(scenario.lengthScale * lengthFactor, sigma * sigmaFactor)
            for lengthFactor, sigmaFactor in costSettings.candidates]

def candidate_operation(representation, name, sites, counts, hierarchySettings,
                        costSettings, q, coordinateSeed):
    """The compiled candidate-to-likelihood function and its fixed coordinates."""
    backend = get_backend(costSettings.backend)
    namespace = backend.namespace
    smoothness = defaultScenarios[name].smoothness
    intercept = hierarchySettings.intercept
    measurement = backend.asarray(counts, dtype=np.float64)
    response = PoissonResponse()
    rng = np.random.default_rng(coordinateSeed)
    if representation == "dna":
        scenario = defaultScenarios[name]
        gp = GaussianProcess.dna(MaternCovariance2D(
            scenario.lengthScale, smoothness, hierarchySettings.variance), q=q, d=2)
        grid = Grid(sites)
        gp.bind(grid)
        coordinate = backend.asarray(rng.standard_normal(gp.parameterDimension),
                                     dtype=np.float64)

        def operation(parameters):
            covariance = MaternCovariance2D(parameters[0], smoothness,
                                            parameters[1] ** 2)
            synthesis = gp.with_covariance_function(covariance)
            eta = intercept + synthesis.evaluate(coordinate, grid)
            return response.log_likelihood(measurement, eta)
        dimension = gp.parameterDimension
    else:
        distances = backend.asarray(cdist(sites, sites), dtype=np.float64)
        identity = backend.eye(len(sites), dtype=np.float64)
        coordinate = backend.asarray(rng.standard_normal(len(sites)), dtype=np.float64)

        def operation(parameters):
            variance = parameters[1] ** 2
            matrix = matern_covariance(distances, parameters[0], smoothness, variance) \
                + costSettings.relativeNugget * variance * identity
            factor = backend.cholesky(matrix)
            eta = intercept + factor @ coordinate
            return response.log_likelihood(measurement, eta)
        dimension = len(sites)
    compiled = backend.compile(operation) if backend.name != "numpy" else operation
    return compiled, dimension, backend, namespace
