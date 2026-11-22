"""Short and long root chains on a spatial count posterior (JMLR Section 6.3).

The fixed-covariance Poisson model of thesis Figure 5.2
(``reproducibility/thesis/chapter5/sglmm.py``) at 1,000 counts. The generating
function is the thesis's, drawn first from the same seed, plus one small
localised wave packet at a higher frequency than the coarse cutoff resolves.
The fine DNA cutoff follows the likelihood-scale truncation rule of the
covariance-cost benchmark (``chapter5/tail.py``) in one dimension. The coarse
cutoff stays at the thesis's 20.

MLDA, tempered MLDA, DART and mixture DART each run with 5 and with 200 MALA
root steps. The Gaussian ratio estimator discards the same share of root
states as in the thesis, 6 of every 25. Mixture DART combines the four
(gamma, tau) components of the thesis heat-equation mixture, which span
localisation and tempering and include plain MLDA. Every MALA step, of the
single-level chains and of every root target, is calibrated to acceptance 1/2
before the chains run; chains start from independent draws of the Laplace
approximation and discard a burn-in of half their sampling length.

Usage, one process per chain, each pinned to one logical CPU:

    python -m reproducibility.jmlr.sglmm_roots calibrate OUTDIR [NAME=VALUE ...]
    python -m reproducibility.jmlr.sglmm_roots chain CASE REPLICATION CPU OUTDIR [pilot]
    python -m reproducibility.jmlr.sglmm_roots run OUTDIR CPU,CPU,...
    python -m reproducibility.jmlr.sglmm_roots time OUTDIR CPU
    python -m reproducibility.jmlr.sglmm_roots summarise OUTDIR FILE

``calibrate`` writes ``OUTDIR/calibration.json`` with the settings, changed
by any NAME=VALUE pairs, and the calibrated steps; every chain reads both.
``run`` runs all chains of the main budgets, one process per chain on the
listed logical CPUs, and resumes an interrupted run. ``time`` measures the
cost per transition of every method's kernel, one at a time on one CPU, and
must run alone on the machine; ``summarise`` divides each chain's ESS per
transition by that cost, so the comparison per second does not depend on
what ran beside the chains.
"""
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from reproducibility.thesis.chapter4 import runtime
from reproducibility.thesis.chapter5 import samplers, sglmm, tail


@dataclass(frozen=True)
class Settings:
    observations: int = 1000
    lengthScale: float = 0.1
    smoothness: float = 2.5
    variance: float = 1.25
    intercept: float = 1.5
    truthResolution: int = 500
    coarseResolution: int = 20
    dataSeed: int = 42
    # The localised wave packet added to the thesis's generating function.
    featureAmplitude: float = 0.5
    featureCentre: float = 0.9
    featureWidth: float = 0.03
    featureFrequency: float = 12.0
    # The likelihood-scale truncation rule of the covariance-cost benchmark.
    epsilon: float = 0.1
    maxResolution: int = 1024
    choleskyNugget: float = 1e-06
    # 'truncated': the fine expansion up to the coarse cutoff; 'coarse-grid':
    # thesis Figure 5.2's separate expansion on the coarse native grid.
    surrogate: str = "truncated"
    finePCNStep: float = 0.1
    rootBurnin: tuple = (6, 25)
    tempering: float = 0.75
    gamma: float = 0.25
    mixture: tuple = ((0.0, 1.0), (0.1, 0.9), (0.5, 0.75), (2.5, 0.5))
    acceptanceGoal: float = 0.5
    calibrationSteps: int = 2000
    calibrationProbes: int = 12
    iatLocations: int = 50
    displayPoints: int = 401
    seed: int = 20261122


@dataclass(frozen=True)
class Case:
    name: str
    method: str
    rootLength: int
    code: int


cases = (
    Case("cholesky-mala", "cholesky-mala", 0, 1),
    Case("dna-mala", "dna-mala", 0, 2),
    Case("mlda-L5", "mlda", 5, 3),
    Case("mlda-tempered-L5", "mlda-tempered", 5, 4),
    Case("dart-L5", "dart", 5, 5),
    Case("dart-mixture-L5", "dart-mixture", 5, 6),
    Case("mlda-L200", "mlda", 200, 7),
    Case("mlda-tempered-L200", "mlda-tempered", 200, 8),
    Case("dart-L200", "dart", 200, 9),
    Case("dart-mixture-L200", "dart-mixture", 200, 10),
)
caseNamed = {case.name: case for case in cases}


@dataclass(frozen=True)
class Budget:
    """Transitions of one chain; burn-in is half the sampling length."""

    samples: int
    chunk: int
    thinning: int

    @property
    def burnin(self):
        return self.samples // 2


# The pilot measures cost and checks the code paths. The main budgets are
# fixed from the pilot timings and not changed afterwards.
pilotBudgets = {
    "cholesky-mala": Budget(200000, 20000, 100), "dna-mala": Budget(200000, 20000, 100),
    "mlda-L5": Budget(40000, 5000, 20), "mlda-tempered-L5": Budget(40000, 5000, 20),
    "dart-L5": Budget(40000, 5000, 20), "dart-mixture-L5": Budget(40000, 5000, 20),
    "mlda-L200": Budget(4000, 500, 2), "mlda-tempered-L200": Budget(4000, 500, 2),
    "dart-L200": Budget(4000, 500, 2), "dart-mixture-L200": Budget(4000, 500, 2),
}
# Fixed from the pilot of 22 Nov 2026 and not changed afterwards. About 2,000
# thinned states per chain; sampling lengths are several hundred IATs.
mainBudgets = {
    "cholesky-mala": Budget(1000000, 50000, 500), "dna-mala": Budget(1000000, 50000, 500),
    "mlda-L5": Budget(200000, 10000, 100), "mlda-tempered-L5": Budget(200000, 10000, 100),
    "dart-L5": Budget(200000, 10000, 100), "dart-mixture-L5": Budget(200000, 10000, 100),
    "mlda-L200": Budget(50000, 1000, 25), "mlda-tempered-L200": Budget(50000, 1000, 25),
    "dart-L200": Budget(50000, 1000, 25), "dart-mixture-L200": Budget(50000, 1000, 25),
}
replications = 7
# Milliseconds per transition in the pilot at 1,000 counts, to start the
# longest chains first.
pilotMilliseconds = {"cholesky-mala": 0.64, "dna-mala": 0.24, "mlda-L5": 1.4,
                     "mlda-tempered-L5": 1.4, "dart-L5": 1.4, "dart-mixture-L5": 1.4,
                     "mlda-L200": 50.0, "mlda-tempered-L200": 50.0, "dart-L200": 50.0,
                     "dart-mixture-L200": 50.0}


# ------------------------------------------------------------------ model
def feature(points, settings):
    """The localised wave packet added to the generating linear predictor."""
    points = np.asarray(points, dtype=float)
    offset = points - settings.featureCentre
    return settings.featureAmplitude * np.exp(
        -0.5 * (offset / settings.featureWidth) ** 2
    ) * np.cos(2.0 * np.pi * settings.featureFrequency * offset)


def fine_cutoff(settings):
    """The smallest q whose omitted variance carries information at most epsilon.

    As in the covariance-cost benchmark: the prior variance beyond q, from
    the spectral weights up to 'maxResolution' plus the remainder beyond it,
    times the expected total count N exp(beta0 + sigma^2/2).
    """
    from styne.gp.dna import DNAGPSpecification
    from styne.statistics import MaternCovariance1D
    covariance = MaternCovariance1D(settings.lengthScale, settings.smoothness,
                                    settings.variance)
    _, expansion = DNAGPSpecification(settings.maxResolution, 1, 1.0).build(covariance)
    weights = np.asarray(expansion.spectralWeights, dtype=float)
    tails = tail.tail_variances(weights, settings.maxResolution, 1)
    remainder = max(settings.variance - 0.5 * math.fsum((weights ** 2).tolist()), 0.0)
    scale = settings.observations * math.exp(settings.intercept + 0.5 * settings.variance)
    return tail.first_below(scale * (tails + remainder), settings.epsilon)


def thesis_settings(settings, q):
    """The settings object the thesis's Problem reads."""
    return replace(
        sglmm.Settings(), observations=settings.observations,
        lengthScale=settings.lengthScale, smoothness=settings.smoothness,
        variance=settings.variance, intercept=settings.intercept,
        truthResolution=settings.truthResolution, resolution=q,
        coarseResolution=settings.coarseResolution, dataSeed=settings.dataSeed,
        choleskyNugget=settings.choleskyNugget, finePCNStep=settings.finePCNStep,
        iatLocations=settings.iatLocations, displayPoints=settings.displayPoints)


def generate_inputs(settings):
    """Sites, counts and the generating function, in the thesis's order.

    The generating coordinates are drawn first, as in the thesis, so the
    function is the thesis's; the wave packet is added before the counts are
    drawn.
    """
    from styne.gp import GaussianProcess
    from styne.statistics import MaternCovariance1D
    from styne.utility.grid import Grid
    rng = np.random.default_rng(settings.dataSeed)
    truthGP = GaussianProcess.dna(MaternCovariance1D(
        settings.lengthScale, settings.smoothness, settings.variance),
        q=settings.truthResolution, d=1)
    coefficient = rng.standard_normal(truthGP.parameterDimension)
    sites = np.sort(rng.uniform(0.0, 1.0, settings.observations))

    def eta(points):
        return (settings.intercept
                + np.asarray(truthGP.evaluate(coefficient, Grid(points[:, None])))
                + feature(points, settings))
    siteEta = eta(sites)
    counts = rng.poisson(np.exp(siteEta)).astype(float)
    display = np.linspace(0.0, 1.0, settings.displayPoints)
    locations = np.linspace(0.0, 1.0, settings.iatLocations)
    return {
        "sites": sites, "counts": counts, "generatingCoefficient": coefficient,
        "siteEta": siteEta, "display": display, "displayEta": eta(display),
        "displayFeature": feature(display, settings), "locations": locations,
        "locationEta": eta(locations),
    }


class TruncatedLikelihood:
    """The fine likelihood of the coarse coordinates, the fine ones at zero.

    The frequency surrogate as a truncation of the fine expansion: the same
    basis functions, evaluated through the fine native grid, with only the
    frequencies up to the coarse cutoff. Thesis Figure 5.2 instead evaluates
    a separate DNA expansion at the coarse cutoff on its own native grid.
    """

    def __init__(self, likelihood, rule):
        self._likelihood = likelihood
        self._rule = rule
        self._fineDimension = len(rule.indices(1))

    @property
    def domainType(self):
        from styne.parameter import Vector
        return Vector

    @property
    def domainDimension(self):
        return len(self._rule.indices(0))

    def _full(self, parameter):
        from styne.backend import infer_backend
        coordinate = parameter.coordinate
        backend = infer_backend(coordinate)
        metadata = backend.metadata(coordinate)
        zeros = backend.zeros(coordinate.shape[:-1] + (self._fineDimension,),
                              dtype=metadata.dtype, device=metadata.device)
        return parameter.with_coordinate(self._rule.merge([coordinate, zeros]))

    def evaluate_log(self, parameter):
        return self._likelihood.evaluate_log(self._full(parameter))

    def evaluate_log_gradient(self, parameter):
        return self._rule.extract(
            0, self._likelihood.evaluate_log_gradient(self._full(parameter)))


def problem_for(settings, backendName="numpy"):
    from styne.statistics import RadonNikodym
    from styne.statistics.interface import DensityInterface
    DensityInterface.register(TruncatedLikelihood)
    q = fine_cutoff(settings)
    inputs = generate_inputs(settings)
    problem = sglmm.Problem(thesis_settings(settings, q), inputs, backendName)
    if settings.surrogate == "truncated":
        problem.surrogate = RadonNikodym(problem.coarseGP.measure, TruncatedLikelihood(
            problem.likelihood, problem.split.rule))
    elif settings.surrogate != "coarse-grid":
        raise ValueError(f"Unknown surrogate {settings.surrogate!r}.")
    return problem, inputs, q


def design(problem, method):
    """The matrix A of eta = beta0 + A x at the sites, on NumPy."""
    gp = problem.gp_of(method)
    return np.asarray(gp.evaluate(np.eye(gp.parameterDimension), problem.sites)).T


def laplace(problem, method):
    """Mode and Cholesky factor of the Hessian there, by damped Newton steps."""
    A = design(problem, method)
    counts = np.asarray(problem.data.measurement, dtype=float).ravel()
    beta0 = problem.settings.intercept

    def potential(x):
        eta = beta0 + A @ x
        return float(np.sum(np.exp(eta) - counts * eta) + 0.5 * x @ x)
    x = np.zeros(A.shape[1])
    for _ in range(200):
        lam = np.exp(beta0 + A @ x)
        gradient = A.T @ (lam - counts) + x
        hessian = A.T @ (lam[:, None] * A) + np.eye(len(x))
        step = np.linalg.solve(hessian, gradient)
        length, value = 1.0, potential(x)
        while potential(x - length * step) > value and length > 1e-8:
            length *= 0.5
        x = x - length * step
        if np.max(np.abs(length * step)) < 1e-10:
            break
    lam = np.exp(beta0 + A @ x)
    hessian = A.T @ (lam[:, None] * A) + np.eye(len(x))
    return x, np.linalg.cholesky(hessian)


def laplace_draw(mode, factor, rng):
    """One draw of N(mode, H^-1) with H = factor factor^T."""
    from scipy.linalg import solve_triangular
    return mode + solve_triangular(factor.T, rng.standard_normal(len(mode)), lower=False)


# --------------------------------------------------------------- samplers
def tempered_surrogate(problem, tau):
    from styne.statistics import RadonNikodym
    from styne.utility.densityarithmetic import LogScalingWrapper
    if tau == 1.0:
        return problem.surrogate
    return RadonNikodym(problem.surrogate.reference,
                        LogScalingWrapper(problem.surrogate.derivative, tau))


def localised_surrogate(problem, gamma, tau):
    """The root target of DART before localisation, as DARTFactory builds it."""
    from styne.mcmc.localised import LocalisedSurrogateDensity
    return LocalisedSurrogateDensity(tempering=tau, surrogateDensity=problem.surrogate,
                                     penaltyMetric=gamma)


def mala(target, backend, step):
    from styne.mcmc.diagnostics import DummyDiagnostics
    factory = samplers.mala_root(backend)
    factory.target = target
    factory.stepSize = step
    factory.diagnostics = DummyDiagnostics()
    return factory.create()


def root_burnin(settings, length):
    share, of = settings.rootBurnin
    return int(round(length * share / of))


def mlda(problem, settings, tau, length, step):
    """MLDA as in thesis Figure 5.2: MALA root, pCN step for the fine block."""
    from styne.mcmc import MetropolisHastings
    from styne.mcmc.diagnostics import DummyDiagnostics
    from styne.mcmc.method.mlda import MLDAProposal
    from styne.mcmc.method.pcn import PCNProposal
    from styne.mcmc.proposal import PartitionedSurrogateProposal
    from styne.mcmc.surrogate import SurrogateTransitionMeasure
    root = mala(tempered_surrogate(problem, tau), problem.backend, step)
    coarse = MLDAProposal(SurrogateTransitionMeasure(root, length))
    fine = PCNProposal(problem.finePrior, settings.finePCNStep)
    proposal = PartitionedSurrogateProposal(problem.split, coarse, fine, problem.finePrior)
    return MetropolisHastings(problem.target, proposal, DummyDiagnostics())


def dart(problem, settings, gamma, tau, length, step):
    """DART as in thesis Figure 5.2, with its own strength, tempering and root."""
    from styne.mcmc import DARTFactory
    from styne.mcmc.diagnostics import DummyDiagnostics
    factory = DARTFactory(root=samplers.mala_root(problem.backend))
    factory.tempering = [tau]
    factory.penaltyMetric = [gamma]
    factory.burnin = root_burnin(settings, length)
    factory.correctionType = "gaussian"
    factory.target = problem.target
    factory.surrogate = [problem.surrogate]
    factory.rootLength = [length]
    factory.partition = problem.split
    factory.finePrior = problem.finePrior
    factory.finePCNStep = settings.finePCNStep
    factory.diagnostics = DummyDiagnostics()
    factory.root.stepSize = step
    return factory.create()


def root_key(gamma, tau):
    return f"root gamma={gamma:g} tau={tau:g}"


def root_targets(settings):
    """Every distinct (gamma, tau) of a root, gamma = 0 for MLDA roots."""
    keys = [(0.0, 1.0), (0.0, settings.tempering), (settings.gamma, settings.tempering)]
    keys += [tuple(map(float, component)) for component in settings.mixture]
    return list(dict.fromkeys(keys))


def build(problem, settings, case, steps):
    """The sampler of ``case`` with its calibrated MALA steps."""
    from styne.mcmc.mixture import Mixture
    if case.method in ("cholesky-mala", "dna-mala"):
        return mala(problem.target_of(case.method), problem.backend, steps[case.method])
    if case.method == "mlda":
        return mlda(problem, settings, 1.0, case.rootLength, steps[root_key(0.0, 1.0)])
    if case.method == "mlda-tempered":
        return mlda(problem, settings, settings.tempering, case.rootLength,
                    steps[root_key(0.0, settings.tempering)])
    if case.method == "dart":
        return dart(problem, settings, settings.gamma, settings.tempering, case.rootLength,
                    steps[root_key(settings.gamma, settings.tempering)])
    components = []
    for gamma, tau in settings.mixture:
        step = steps[root_key(gamma, tau)]
        components.append(
            mlda(problem, settings, tau, case.rootLength, step) if gamma == 0
            else dart(problem, settings, gamma, tau, case.rootLength, step))
    return Mixture(components, [1.0 / len(components)] * len(components))


# ------------------------------------------------------------ calibration
def acceptance_of(sums):
    """Accepted transitions of a trajectory, summed over mixture components."""
    if "accepted" in sums:
        return float(np.asarray(sums["accepted"]))
    return float(sum(np.asarray(part["accepted"]) for part in sums["components"]))


def calibrate_step(target, start, backend, rng, settings):
    """Log-bisection of a MALA step to the acceptance goal, from ``start``."""
    from styne.parameter import Vector
    low, high, rows = 1e-4, 1.0, []
    position = Vector(backend.asarray(start, dtype=np.float64))
    for _ in range(settings.calibrationProbes):
        step = math.sqrt(low * high)
        run = mala(target, backend, step).compiled_trajectory(
            settings.calibrationSteps, thinning=settings.calibrationSteps)
        trajectory = run(position, rng)
        rng = trajectory.rng
        rate = acceptance_of(trajectory.sums) / settings.calibrationSteps
        rows.append((step, rate))
        if rate > settings.acceptanceGoal:
            low = step
        else:
            high = step
    step = math.sqrt(low * high)
    return step, rows


def settings_from(record):
    """The Settings of a saved record, its JSON lists as tuples again."""
    values = {key: tuple(tuple(v) if isinstance(v, list) else v for v in value)
              if isinstance(value, list) else value for key, value in record.items()}
    return Settings(**values)


def calibrate(outdir, settings=Settings()):
    """Calibrate the single-level chains and every root target at the mode."""
    from styne.parameter import Vector
    backend = runtime.jax_backend()
    problem, _, q = problem_for(settings, backend.name)
    reader, _, _ = problem_for(settings)
    result = {"settings": asdict(settings), "fineCutoff": q, "steps": {}, "probes": {}}
    rng = runtime.random_state(backend, settings.seed, 49, 0)
    for method in ("cholesky-mala", "dna-mala"):
        mode, _ = laplace(reader, method)
        step, rows = calibrate_step(problem.target_of(method), mode, backend, rng, settings)
        result["steps"][method], result["probes"][method] = step, rows
        print(method, f"{step:.4g}", rows[-1], flush=True)
    mode, _ = laplace(reader, "dna-mala")
    coarse = np.asarray(reader.split.rule.extract(0, mode))
    location = Vector(backend.asarray(coarse, dtype=np.float64))
    for gamma, tau in root_targets(settings):
        target = (tempered_surrogate(problem, tau) if gamma == 0
                  else localised_surrogate(problem, gamma, tau).with_location(location))
        step, rows = calibrate_step(target, coarse, backend, rng, settings)
        result["steps"][root_key(gamma, tau)] = step
        result["probes"][root_key(gamma, tau)] = rows
        print(root_key(gamma, tau), f"{step:.4g}", rows[-1], flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(outdir / "calibration.json", result)
    return result


# ------------------------------------------------------------------ chains
def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(temporary, path)


# ------------------------------------------------------------------ timing
# Transitions per timed repeat, a multiple of each case's thinning: a few
# seconds per repeat at 1,000 counts.
timingTransitions = {
    "cholesky-mala": 20000, "dna-mala": 20000,
    "mlda-L5": 5000, "mlda-tempered-L5": 5000, "dart-L5": 5000, "dart-mixture-L5": 5000,
    "mlda-L200": 200, "mlda-tempered-L200": 200, "dart-L200": 200, "dart-mixture-L200": 200,
}
timingRepeats = 5
# The surrogate methods at one root length evaluate the surrogate and the
# target equally often per transition, so they share one cost: the median
# of these methods' timed costs. Mixture DART's compiled four-way branch runs
# faster than any of its components alone, a compiler effect that its own
# timing would credit to the method.
sharedCostMethods = ("mlda", "mlda-tempered", "dart")


def time_kernels(outdir, cpu):
    """Seconds per transition of every method's kernel, alone on one CPU.

    The chains share the machine while they run, so their own timings
    depend on what runs beside them: memory bandwidth and cache for the dense
    Cholesky products, the hyperthread sibling for every chain. Here each
    kernel runs alone, in this process pinned to ``cpu``, from a Laplace
    draw: two untimed repeats (the first compiles, the second retraces with the
    state the first returns), then the minimum of ``timingRepeats`` timed
    repeats, the usual estimate of a kernel's cost since anything else on the
    machine only adds time. Run it on an otherwise idle machine.
    """
    import platform
    import styne
    from styne.parameter import Vector
    calibration = json.loads((outdir / "calibration.json").read_text())
    settings = settings_from(calibration["settings"])
    backend = runtime.jax_backend()
    problem, _, q = problem_for(settings, backend.name)
    reader, _, _ = problem_for(settings)
    record = {"cpu": cpu, "machine": platform.processor(), "repeats": timingRepeats,
              "transitions": timingTransitions, "fineCutoff": q, "styne": styne.__file__,
              "seconds": {}, "secondsPerTransition": {}}
    modes = {}
    for case in cases:
        sampler = build(problem, settings, case, calibration["steps"])
        single = "cholesky-mala" if case.method == "cholesky-mala" else "dna-mala"
        if single not in modes:
            modes[single] = laplace(reader, single)
        mode, factor = modes[single]
        start = laplace_draw(mode, factor, np.random.default_rng([settings.seed, 49, 0, case.code]))
        position = Vector(backend.asarray(start, dtype=np.float64))
        rng = runtime.random_state(backend, settings.seed, 49, 0, case.code)
        count = timingTransitions[case.name]
        advance = sampler.compiled_trajectory(
            count, thinning=mainBudgets[case.name].thinning,
            readout=problem.readout(case.method))
        seconds = []
        for repeat in range(timingRepeats + 2):
            began = time.perf_counter()
            trajectory = advance(position, rng)
            np.asarray(trajectory.readouts)
            np.asarray(trajectory.coordinates)
            if repeat >= 2:
                seconds.append(time.perf_counter() - began)
            position, rng = trajectory.final, trajectory.rng
        record["seconds"][case.name] = seconds
        record["secondsPerTransition"][case.name] = float(min(seconds)) / count
        print(case.name, f"{1000 * record['secondsPerTransition'][case.name]:.4f} ms",
              flush=True)
    write_json(outdir / "timing.json", record)
    return record


def costs_from(timing):
    """Cost per transition of each case: own time for MALA, shared otherwise."""
    timed = timing["secondsPerTransition"]
    shared = {length: float(np.median([timed[f"{m}-L{length}"] for m in sharedCostMethods]))
              for length in sorted({c.rootLength for c in cases if c.rootLength})}
    return {case.name: shared[case.rootLength] if case.rootLength else timed[case.name]
            for case in cases}


def counts_of(sums):
    """Accepted counts per component, and selections, as plain lists."""
    if "accepted" in sums:
        return {"accepted": float(np.asarray(sums["accepted"]))}
    return {"accepted": [float(np.asarray(part["accepted"])) for part in sums["components"]],
            "selected": [float(v) for v in np.asarray(sums["selected"])]}


def run_chain(caseName, replication, outdir, budgets):
    """One chain of ``caseName``: burn-in, then timed sampling chunks."""
    import styne
    from styne.parameter import Vector
    from reproducibility.thesis.fig05spatial import iat_per_location
    case = caseNamed[caseName]
    budget = budgets[caseName]
    calibration = json.loads((outdir / "calibration.json").read_text())
    settings = settings_from(calibration["settings"])
    folder = outdir / caseName / str(replication)
    folder.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    backend = runtime.jax_backend()
    problem, _, q = problem_for(settings, backend.name)
    reader, _, _ = problem_for(settings)
    if q != calibration["fineCutoff"]:
        raise ValueError("The calibration belongs to another fine cutoff.")
    sampler = build(problem, settings, case, calibration["steps"])
    single = "cholesky-mala" if case.method == "cholesky-mala" else "dna-mala"
    mode, factor = laplace(reader, single)
    start = laplace_draw(mode, factor, np.random.default_rng(
        [settings.seed, 49, case.method == "cholesky-mala", replication]))
    position = Vector(backend.asarray(start, dtype=np.float64))
    rng = runtime.random_state(backend, settings.seed, 49, case.code, replication)
    advance = sampler.compiled_trajectory(budget.chunk, thinning=budget.thinning,
                                          readout=problem.readout(case.method))
    setup = time.perf_counter() - began
    record = {"case": asdict(case), "replication": replication, "budget": asdict(budget),
              "styne": styne.__file__, "settings": asdict(settings),
              "burnin": budget.burnin, "fineCutoff": q, "steps": calibration["steps"],
              "setupSeconds": setup, "burninSeconds": [], "burninCounts": [],
              "sampleSeconds": [], "sampleCounts": []}
    for _ in range(budget.burnin // budget.chunk):
        began = time.perf_counter()
        trajectory = advance(position, rng)
        np.asarray(trajectory.readouts)
        record["burninSeconds"].append(time.perf_counter() - began)
        record["burninCounts"].append(counts_of(trajectory.sums))
        position, rng = trajectory.final, trajectory.rng
    readouts = np.empty((budget.samples, settings.iatLocations), dtype=np.float32)
    states = np.empty((budget.samples // budget.thinning, len(start)))
    for index in range(budget.samples // budget.chunk):
        began = time.perf_counter()
        trajectory = advance(position, rng)
        values = np.asarray(trajectory.readouts)
        coordinates = np.asarray(trajectory.coordinates)
        record["sampleSeconds"].append(time.perf_counter() - began)
        record["sampleCounts"].append(counts_of(trajectory.sums))
        position, rng = trajectory.final, trajectory.rng
        first = index * budget.chunk
        readouts[first:first + budget.chunk] = values
        states[first // budget.thinning:(first + budget.chunk) // budget.thinning] = coordinates
        print(caseName, replication, f"chunk {index + 1}", time.strftime("%H:%M:%S"), flush=True)
    iats = iat_per_location(readouts)
    seconds = float(np.sum(record["sampleSeconds"]))
    ess = budget.samples / iats
    record.update(iat=iats.tolist(), essPer1000=(1000.0 * ess / budget.samples).tolist(),
                  essPerSecond=(ess / seconds).tolist(), sampleSecondsTotal=seconds)
    np.save(folder / "readouts.npy", readouts)
    np.save(folder / "states.npy", states)
    write_json(folder / "summary.json", record)
    return record


def summarise(outdir, target, reconstruct="dart-L200"):
    """The figure data: rates per chain, the reconstruction and the truth."""
    settings = settings_from(json.loads((outdir / "calibration.json").read_text())["settings"])
    timingPath = outdir / "timing.json"
    if not timingPath.exists():
        raise SystemExit(f"{timingPath} is missing: run the time command first.")
    timing = json.loads(timingPath.read_text())
    costs = costs_from(timing)
    reader, inputs, q = problem_for(settings)
    rows = {}
    for case in cases:
        summaries = sorted((outdir / case.name).glob("*/summary.json"))
        records = [json.loads(path.read_text()) for path in summaries]
        if not records:
            continue
        rows[case.name] = {
            "replications": [r["replication"] for r in records],
            "meanESSPer1000": [float(np.mean(r["essPer1000"])) for r in records],
            "worstESSPer1000": [float(np.min(r["essPer1000"])) for r in records],
            "essPerSecond": [float(np.mean(r["essPer1000"])) / 1000 / costs[case.name]
                             for r in records],
            "acceptance": [acceptance_rate(r) for r in records],
            "secondsPerTransition": costs[case.name],
            "chainSecondsPerTransition": [r["sampleSecondsTotal"] / r["budget"]["samples"]
                                          for r in records],
            "samples": records[0]["budget"]["samples"]}
    draws = [reader.display_eta("dna-mala", np.load(path))
             for path in sorted((outdir / reconstruct).glob("*/states.npy"))]
    values = np.concatenate(draws)
    lower, upper = np.quantile(values, [0.025, 0.975], axis=0, method="linear")
    figure = {"settings": asdict(settings), "fineCutoff": q, "rates": rows,
              "timing": {"secondsPerTransition": timing["secondsPerTransition"],
                         "machine": timing["machine"], "repeats": timing["repeats"],
                         "sharedCostMethods": list(sharedCostMethods)},
              "reconstruction": {"method": reconstruct, "draws": int(values.shape[0]),
                                 "mean": values.mean(axis=0).tolist(),
                                 "lower": lower.tolist(), "upper": upper.tolist()},
              "display": inputs["display"].tolist(), "truth": inputs["displayEta"].tolist(),
              "feature": inputs["displayFeature"].tolist(), "sites": inputs["sites"].tolist(),
              "counts": inputs["counts"].tolist()}
    write_json(target, figure)
    return figure


def acceptance_rate(record):
    samples = record["budget"]["samples"]
    counts = record["sampleCounts"]
    if isinstance(counts[0]["accepted"], float):
        return sum(c["accepted"] for c in counts) / samples
    return sum(sum(c["accepted"]) for c in counts) / samples


def pin_cpu(index):
    """Single-threaded numerics on one logical CPU, before JAX starts."""
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.setdefault("XLA_FLAGS", runtime.singleThread)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.SetProcessAffinityMask(wintypes.HANDLE(-1), ctypes.c_size_t(1 << index)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {index})


def schedule(outdir, cpus, budgets=mainBudgets, count=replications):
    """Run every missing chain, one process per chain, longest first.

    Each CPU in ``cpus`` takes the next chain when its previous one ends; a
    chain whose summary exists is skipped, so an interrupted run resumes.
    """
    import queue
    import subprocess
    import threading
    jobs = sorted(((case.name, rep) for case in cases for rep in range(count)
                   if not (outdir / case.name / str(rep) / "summary.json").exists()),
                  key=lambda job: -1.5 * budgets[job[0]].samples * pilotMilliseconds[job[0]])
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    (outdir / "logs").mkdir(parents=True, exist_ok=True)
    failures = []

    def worker(cpu):
        while True:
            try:
                name, rep = pending.get_nowait()
            except queue.Empty:
                return
            with open(outdir / "logs" / f"{name}-{rep}.txt", "w") as log:
                code = subprocess.call(
                    [sys.executable, "-m", "reproducibility.jmlr.sglmm_roots", "chain",
                     name, str(rep), str(cpu), str(outdir)], stdout=log, stderr=subprocess.STDOUT)
            print(name, rep, f"cpu {cpu}", "exit", code, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
            if code:
                failures.append((name, rep))

    threads = [threading.Thread(target=worker, args=(cpu,)) for cpu in cpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print("finished;", len(jobs), "chains;", "failed:", failures or "none", flush=True)


def main(arguments):
    command = arguments[0] if arguments else ""
    if command == "calibrate":
        pin_cpu(0)
        changes = dict(pair.split("=", 1) for pair in arguments[2:])
        defaults = Settings()
        typed = {key: type(getattr(defaults, key))(value) for key, value in changes.items()}
        calibrate(Path(arguments[1]), replace(defaults, **typed))
    elif command == "chain":
        caseName, replication, cpu, outdir = arguments[1:5]
        pin_cpu(int(cpu))
        budgets = pilotBudgets if arguments[5:] == ["pilot"] else mainBudgets
        run_chain(caseName, int(replication), Path(outdir), budgets)
    elif command == "run":
        schedule(Path(arguments[1]), [int(cpu) for cpu in arguments[2].split(",")])
    elif command == "time":
        cpu = int(arguments[2])
        pin_cpu(cpu)
        time_kernels(Path(arguments[1]), cpu)
    elif command == "summarise":
        summarise(Path(arguments[1]), Path(arguments[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
