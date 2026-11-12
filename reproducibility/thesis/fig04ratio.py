"""Figure 4.2. Independent pCN roots for the two normalising-ratio estimators."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular

from reproducibility.thesis.chapter4 import design, figures, runtime, samplers
from styne.mcmc.method.ratio import NormalisingRatioEstimator
from styne.parameter.vector import Vector
from styne.statistics.covariance import DenseCovarianceMatrix
from styne.statistics.gaussian import GaussianDensity
from styne.statistics.stationary import MaternCovariance1D

sliceCodes = {"upper": 1, "lower": 2}


@dataclass(frozen=True)
class RatioCell:
    slice: str
    dimension: int
    gamma: float
    burnin: int
    samples: int
    beta: float
    seedRoot: int = 4710520272
    firstRoot: int = 0

    @property
    def rootLength(self):
        return self.burnin + self.samples


def matern_covariance(dimension):
    """styne's Matern covariance at ``dimension`` equally spaced sites in [0, 1]."""
    ratio = design.ratioDesign
    sites = np.linspace(0.0, 1.0, dimension)
    covariance = MaternCovariance1D(
        ratio.lengthScale, ratio.smoothness, ratio.marginalVariance
    )
    return np.asarray(covariance.evaluate_covariance(sites, sites), dtype=float)

def geometry(dimension):
    """C and the Gaussian surrogate mean x = 0 of a cell."""
    return matern_covariance(dimension), np.zeros(dimension, dtype=float)

def log_normaliser(covariance, gamma):
    """The map y -> log N_y, up to a constant, for the proposal localised at y.

    N_y is the integral of exp(-tau v^T C^-1 v/2 - gamma |v - y|^2/2) over v.
    With P = tau C^-1 + gamma I it equals c exp((gamma^2 y^T P^-1 y
    - gamma |y|^2)/2), where c does not depend on y, so the difference at x'
    and x is the exact log ratio log(N_x'/N_x) that both estimators estimate.
    """
    dimension = covariance.shape[0]
    precision = design.ratioDesign.tempering * np.linalg.inv(covariance) \
        + gamma * np.eye(dimension)
    factor = np.linalg.cholesky(precision)

    def evaluate(location):
        location = np.asarray(location, dtype=float)
        whitened = solve_triangular(factor, gamma * location, lower=True)
        return float(0.5 * whitened @ whitened - 0.5 * gamma * location @ location)

    return evaluate

def root_proposal(cell: RatioCell, covariance, backend):
    """styne's DART proposal of ``cell``, which carries its root and estimator."""
    surrogate = GaussianDensity(
        DenseCovarianceMatrix(backend.asarray(covariance)),
        Vector(backend.zeros(cell.dimension, dtype=np.float64)),
    )
    factory = samplers.dart_factory(surrogate, [surrogate])
    factory.penaltyMetric = [float(cell.gamma)]
    factory.tempering = [design.ratioDesign.tempering]
    factory.rootLength = [cell.rootLength]
    factory.burnin = [cell.burnin]
    factory.root.beta = float(cell.beta)
    return factory.create().proposal

def root_stream(cell: RatioCell, index, backend):
    """The random state of root ``index`` of the block ``cell``."""
    return runtime.random_state(
        backend, cell.seedRoot, design.experimentCodes["ratio"],
        sliceCodes[cell.slice], cell.dimension, int(round(cell.gamma * 1e6)),
        cell.samples, cell.burnin, cell.firstRoot + index)

def compiled_root(measure, backend):
    def root(start, rng):
        return measure.transition_trajectory(start, rng)[2]

    return backend.compile(root) if backend.capabilities.transformedLoops else root


def quartiles(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    lower, median, upper = np.quantile(values, (0.25, 0.5, 0.75))
    return {"median": float(median), "lower": float(lower), "upper": float(upper),
            "count": int(values.size)}

def errors(cell, roots=1000):
    backend = runtime.jax_backend()
    covariance, current = geometry(cell.dimension)
    measure = root_proposal(cell, covariance, backend).measure
    exactLogNormaliser = log_normaliser(covariance, cell.gamma)
    root = compiled_root(measure, backend)
    estimators = {name: NormalisingRatioEstimator(cell.burnin, 1, name)
                  for name in ("importance", "gaussian")}
    state = Vector(backend.asarray(current))
    logCurrent = exactLogNormaliser(current)
    results = {name: [] for name in estimators}
    for index in range(roots):
        trajectory = root(state, root_stream(cell, index, backend))
        proposed = Vector(trajectory[-1])
        exact = exactLogNormaliser(np.asarray(trajectory[-1])) - logCurrent
        for name, estimator in estimators.items():
            value = estimator.log_ratio_estimate(state, proposed, trajectory,
                                                 penaltyMetric=cell.gamma)
            results[name].append(abs(float(np.asarray(value)) - exact))
    return results


# Published pCN steps, each calibrated separately at its target acceptance.
points = (
    RatioCell('lower', 2, 0.1, 5, 20, 0.5623413251903491),
    RatioCell('lower', 2, 0.1, 25, 100, 0.5623413251903491),
    RatioCell('lower', 2, 0.1, 125, 500, 0.7498942093324559),
    RatioCell('lower', 2, 0.1, 500, 2000, 0.7498942093324559),
    RatioCell('lower', 2, 0.1, 2500, 10000, 0.7498942093324559),
    RatioCell('lower', 2, 0.1, 6250, 25000, 0.7498942093324559),
    RatioCell('lower', 2, 0.1, 12500, 50000, 0.7498942093324559),
    RatioCell('lower', 16, 0.1, 5, 20, 0.15399265260594922),
    RatioCell('lower', 16, 0.1, 25, 100, 0.1778279410038923),
    RatioCell('lower', 16, 0.1, 125, 500, 0.1778279410038923),
    RatioCell('lower', 16, 0.1, 500, 2000, 0.1778279410038923),
    RatioCell('lower', 16, 0.1, 2500, 10000, 0.1778279410038923),
    RatioCell('lower', 16, 0.1, 6250, 25000, 0.1778279410038923),
    RatioCell('lower', 16, 0.1, 12500, 50000, 0.1778279410038923),
    RatioCell('lower', 64, 0.1, 5, 20, 0.04869675251658631),
    RatioCell('lower', 64, 0.1, 25, 100, 0.05232991146814947),
    RatioCell('lower', 64, 0.1, 125, 500, 0.05623413251903491),
    RatioCell('lower', 64, 0.1, 500, 2000, 0.05623413251903491),
    RatioCell('lower', 64, 0.1, 2500, 10000, 0.05623413251903491),
    RatioCell('lower', 64, 0.1, 6250, 25000, 0.05623413251903491),
    RatioCell('lower', 64, 0.1, 12500, 50000, 0.05623413251903491),
    RatioCell('upper', 16, 0.01, 3000, 6000, 0.05623413251903491),
    RatioCell('upper', 16, 0.023714, 3000, 6000, 0.07498942093324559),
    RatioCell('upper', 16, 0.056234, 3000, 6000, 0.1333521432163324),
    RatioCell('upper', 16, 0.133352, 3000, 6000, 0.2053525026457146),
    RatioCell('upper', 16, 0.316228, 3000, 6000, 0.31622776601683794),
    RatioCell('upper', 16, 0.749894, 3000, 6000, 0.5623413251903491),
    RatioCell('upper', 16, 1.778279, 3000, 6000, 1.0),
    RatioCell('upper', 16, 4.216965, 3000, 6000, 1.0),
    RatioCell('upper', 16, 10.0, 3000, 6000, 1.0),
)


def run(output, plt, roots=1000):
    rows = []
    for cell in points:
        print(f"{cell.slice}, d={cell.dimension}, gamma={cell.gamma:g}, n={cell.samples}", flush=True)
        estimates = errors(cell, roots)
        rows.append(dict(slice=cell.slice, dimension=cell.dimension, gamma=cell.gamma,
                         samples=cell.samples,
                         errors={name: quartiles(values) for name, values in estimates.items()}))
    return figures.ratio({"rows": rows}, output / "ratio-gaussian-author-production", plt)
