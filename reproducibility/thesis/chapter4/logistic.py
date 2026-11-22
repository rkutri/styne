"""Bayesian logistic regression with a fixed Laplace surrogate.

The posterior and its whitened coordinates are those of the existing
experiment, generated from the same data seed. DART and DART (mixture) draw
exact Gaussian proposals and use exact normalising ratios. The chains of the
efficiency sweep, the running means and the independent reference are
separate jobs with checkpoints.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from reproducibility import support
from reproducibility.thesis.chapter4 import design, runtime, samplers
from styne.parameter.vector import Vector
from styne.statistics.covariance import DenseCovarianceMatrix
from styne.statistics.logistic import LogisticPosterior


@dataclass(frozen=True)
class LogisticProblem:
    features: np.ndarray
    responses: np.ndarray
    mapCoordinate: np.ndarray
    hessian: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    solver: dict

    @property
    def dimension(self) -> int:
        return self.features.shape[1]

    @property
    def slowDirection(self):
        """An eigenvector of the MAP Hessian with smallest eigenvalue."""
        return self.eigenvectors[:, 0]


@lru_cache(maxsize=None)
def problem(dimension) -> LogisticProblem:
    """Data, whitened design, MAP and Hessian at ``dimension``.

    The covariates have entries +-d^-1/2, the responses follow theta* = 1 and
    the design is whitened by Sigma_C^-1/2/sqrt(alpha), so the coordinate
    prior is N(0, I).
    """
    setting = design.logisticDesign
    rng = np.random.default_rng(setting.dataSeed)
    covariates = rng.choice((-1.0, 1.0), size=(setting.observations, dimension))
    covariates /= np.linalg.norm(covariates, axis=1, keepdims=True)
    probabilities = expit(covariates @ np.ones(dimension))
    responses = rng.binomial(1, probabilities).astype(float)
    sampleCovariance = covariates.T @ covariates / setting.observations
    values, vectors = np.linalg.eigh(sampleCovariance)
    inverseRoot = (vectors / np.sqrt(values)) @ vectors.T
    features = covariates @ inverseRoot / np.sqrt(setting.physicalAlpha)

    def objective(coordinate):
        predictor = features @ coordinate
        return (np.sum(np.logaddexp(0.0, predictor) - responses * predictor)
                + 0.5 * setting.priorPrecision * coordinate @ coordinate)

    def gradient(coordinate):
        return (features.T @ (expit(features @ coordinate) - responses)
                + setting.priorPrecision * coordinate)

    optimisation = minimize(
        objective, np.zeros(dimension), jac=gradient, method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1_000},
    )
    if not optimisation.success:
        raise RuntimeError("MAP optimisation failed: " + str(optimisation.message))
    mapCoordinate = np.asarray(optimisation.x, dtype=float)
    weights = expit(features @ mapCoordinate)
    weights = weights * (1.0 - weights)
    hessian = (features.T * weights) @ features \
        + setting.priorPrecision * np.eye(dimension)
    finalGradient = gradient(mapCoordinate)
    message = str(optimisation.message).upper()
    checks = {
        "success": bool(optimisation.success),
        "message": str(optimisation.message),
        "terminatedBy": ("projected gradient tolerance" if "PGTOL" in message
                         or "PROJECTED" in message else "objective reduction"
                         if "FACTR" in message or "REDUCTION" in message
                         else "other"),
        "iterations": int(optimisation.nit),
        "objective": float(optimisation.fun),
        "gradientNorm": float(np.linalg.norm(finalGradient)),
        "finite": bool(np.all(np.isfinite(mapCoordinate))
                       and np.isfinite(optimisation.fun)
                       and np.all(np.isfinite(finalGradient))
                       and np.all(np.isfinite(hessian))),
    }
    np.linalg.cholesky(hessian)
    if not checks["finite"]:
        raise RuntimeError("MAP or Hessian is not finite.")
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    return LogisticProblem(features, responses, mapCoordinate, hessian,
                           eigenvalues, eigenvectors, checks)


def posterior(dimension):
    current = problem(dimension)
    return LogisticPosterior(current.features, current.responses,
                             design.logisticDesign.priorPrecision)


def mixture_gammas(dimension):
    """The four mixture localisations gamma_ref (0.01, 0.1, 1, 10)."""
    current = problem(dimension)
    reference = dimension / np.trace(np.linalg.inv(current.hessian))
    return tuple(float(reference * multiplier)
                 for multiplier in design.logisticDesign.mixtureMultipliers)


def sampler(method, dimension, parameter, backend=None):
    """The styne sampler of ``method`` at its parameter, on ``backend``.

    The parameter is gamma for DART, a multiplier of the MAP Hessian B for
    DART (Hessian), a step size for MRW and MALA and the normalised root
    step q for MLDA. DART (Hessian) uses multiplier 1 in the supplementary
    experiment. NumPy is the default backend.
    """
    setting = design.logisticDesign
    current = problem(dimension)
    target = posterior(dimension)
    backend = runtime.numpy_backend() if backend is None else backend
    if method in ("dart", "dart-mixture", "dart-hessian"):
        approximation = samplers.laplace_approximation(
            current.mapCoordinate, current.hessian, setting.tempering, backend)
        if method == "dart":
            return samplers.exact_dart(target, approximation, parameter)
        if method == "dart-hessian":
            # This container represents precision, not proposal covariance.
            # The local Gaussian has mean (tau*x_MAP + r*x)/(tau+r)
            # and covariance B^-1/(tau+r), where r is this multiplier.
            metric = DenseCovarianceMatrix(backend.asarray(
                parameter * current.hessian))
            return samplers.exact_dart(target, approximation, metric)
        return samplers.exact_dart_mixture(target, approximation,
                                           mixture_gammas(dimension))
    if method == "mala":
        return samplers.mala(target, parameter)
    if method == "mrw":
        return samplers.mrw(target, parameter, backend)
    if method == "mlda":
        return samplers.mlda(target, current.mapCoordinate, current.hessian,
                             parameter, setting.mldaRootLength, backend)
    raise ValueError("Unknown logistic method: " + repr(method))


@dataclass(frozen=True)
class LogisticChain:
    """One chain of the logistic experiment.

    ``task`` is sweep, running-mean or reference. Within a replication, every
    method of a task starts from the same draw.
    """

    task: str
    dimension: int
    method: str
    replication: int
    parameter: float
    gammaIndex: int
    burnin: int
    samples: int
    seedRoot: int

    def record(self) -> dict:
        return asdict(self)

    @property
    def code(self) -> int:
        return design.experimentCodes["logistic-" + self.task]


def start(chain: LogisticChain):
    """The initial state shared by the methods of a replication.

    The sweep starts from the Laplace approximation N(x_MAP, B^-1), the
    running means and the reference from the coordinate prior N(0, I).
    """
    draw = design.stream(chain.seedRoot, chain.code, chain.dimension,
                         chain.replication, 0).standard_normal(chain.dimension)
    if chain.task != "sweep":
        return draw
    current = problem(chain.dimension)
    factor = np.linalg.cholesky(current.hessian)
    return current.mapCoordinate + np.linalg.solve(factor.T, draw)


def chain_stream(chain: LogisticChain, backend=None):
    """The random state of the chain, distinct for every method and scale."""
    backend = runtime.numpy_backend() if backend is None else backend
    return runtime.random_state(backend, chain.seedRoot, chain.code, chain.dimension,
                                chain.replication, design.methodCodes[chain.method],
                                chain.gammaIndex + 1)


def running_mean_grid():
    setting = design.logisticDesign
    return np.unique(np.geomspace(
        1, setting.runningMeanTransitions, setting.runningMeanGrid).astype(int))


def readout_of(chain, current, backend):
    """What a chain keeps after every transition after burn-in."""
    if chain.task == "sweep":
        direction = backend.asarray(current.slowDirection)
        return lambda parameter: parameter.coordinate @ direction
    return lambda parameter: parameter.coordinate


def run(chain: LogisticChain, directory, identity, backendName="jax"):
    """Run or resume ``chain``, keeping what its task reports.

    The sweep keeps the projection of every state after burn-in on the slow
    direction. The running-mean task keeps the running coordinate means on a
    fixed grid of iterations. The reference keeps coordinate sums and batch
    means of every state after burn-in. On JAX each chunk is one compiled
    styne trajectory with the task's read-out.
    """
    setting = design.logisticDesign
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "chain.npz"
    backend = runtime.backend_named(backendName)
    current = problem(chain.dimension)
    method = sampler(chain.method, chain.dimension, chain.parameter, backend)
    total = chain.burnin + chain.samples
    dimension = chain.dimension
    if checkpoint.exists():
        saved = support.load_checkpoint(checkpoint, identity)
        if support.canonical(saved["chain"]) != support.canonical(chain.record()):
            raise ValueError("Checkpoint belongs to another logistic chain.")
        if saved["complete"]:
            return saved
        parameter = Vector(backend.asarray(np.asarray(saved["coordinate"])))
        rng = runtime.restored_state(saved["rng"])
        done = int(saved["done"])
        accepted = dict(saved["accepted"])
        sums = np.asarray(saved["sums"], dtype=float)
        batch = np.asarray(saved["batch"], dtype=float)
    else:
        rng = chain_stream(chain, backend)
        parameter = Vector(backend.asarray(start(chain)))
        done = 0
        accepted = {"burnin": 0, "samples": 0}
        sums = np.zeros(dimension)
        batch = np.zeros(dimension)
    grid = running_mean_grid()
    readout = readout_of(chain, current, backend)
    interval = setting.checkpointInterval if chain.task != "reference" \
        else 4 * setting.checkpointInterval
    runners = {}
    while done < total:
        burning = done < chain.burnin
        count = min(interval, (chain.burnin if burning else total) - done)
        key = (count, burning)
        if key not in runners:
            runners[key] = method.compiled_trajectory(
                count, thinning=count, readout=None if burning else readout) \
                if backend.capabilities.transformedLoops else None
        if runners[key] is not None:
            trajectory = runners[key](parameter, rng)
            parameter, rng = trajectory.final, trajectory.rng
            # A Mixture reports its sums per component, so its chains add
            # the components' counts.
            stepSums = trajectory.sums
            if "accepted" in stepSums:
                outcome = int(np.asarray(stepSums["accepted"]))
            else:
                outcome = int(sum(np.asarray(part["accepted"])
                                  for part in stepSums["components"]))
            values = None if burning else np.asarray(trajectory.readouts)
        else:
            parameter, rng, outcome, values = stepped(
                method, parameter, rng, count, None if burning else readout)
        projections, gridMeans, batchMeans = [], [], []
        if burning:
            accepted["burnin"] += outcome
        else:
            accepted["samples"] += outcome
            first = done - chain.burnin
            if chain.task == "sweep":
                projections = values
            else:
                cumulative = sums + np.cumsum(values, axis=0)
                if chain.task == "running-mean":
                    indices = np.arange(first + 1, first + count + 1)
                    keep = np.isin(indices, grid)
                    gridMeans = cumulative[keep] / indices[keep][:, None]
                else:
                    for offset in range(0, count, setting.referenceBatch):
                        piece = values[offset:offset + setting.referenceBatch]
                        batch = batch + piece.sum(axis=0)
                        if (first + offset + len(piece)) % setting.referenceBatch == 0:
                            batchMeans.append(batch / setting.referenceBatch)
                            batch = np.zeros(dimension)
                sums = cumulative[-1]
        done += count
        support.append_checkpoint(checkpoint, identity, {
            "chain": chain.record(),
            "coordinate": np.asarray(parameter.coordinate, dtype=float),
            "rng": runtime.stored_state(rng), "done": done,
            "complete": done >= total, "accepted": accepted,
            "sums": sums, "batch": batch, "start": start(chain),
        }, {"projection": np.asarray(projections, dtype=float).reshape(-1),
            "gridMeans": np.asarray(gridMeans, dtype=float).reshape(-1, dimension),
            "batchMeans": np.asarray(batchMeans, dtype=float).reshape(-1, dimension)},
            {"projection": 0, "gridMeans": 0, "batchMeans": 0})
    return support.load_checkpoint(checkpoint, identity)


def stepped(method, parameter, rng, count, readout):
    """A NumPy chunk of ``count`` transitions and the read-out of each state."""
    state = method.initial_state(parameter)
    accepted, values = 0, []
    for _ in range(count):
        state, transition, rng = method.step(state, rng)
        accepted += bool(np.asarray(transition.outcome))
        if readout is not None:
            values.append(np.asarray(readout(state.parameter)))
    return state.parameter, rng, accepted, (np.asarray(values) if readout else None)
