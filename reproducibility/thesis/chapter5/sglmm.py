"""Fixed-covariance Poisson model and sampler construction for Figure 5.2."""
from dataclasses import dataclass

import numpy as np

from reproducibility.thesis.chapter5 import samplers
from styne.backend import get_backend
from styne.gp import DNACoarseFinePartition, GaussianProcess
from styne.mcmc import DARTFactory, MetropolisHastings
from styne.mcmc.diagnostics import DummyDiagnostics
from styne.mcmc.method.mlda import MLDAProposal
from styne.mcmc.method.pcn import PCNProposal
from styne.mcmc.proposal import PartitionedSurrogateProposal
from styne.mcmc.surrogate import SurrogateTransitionMeasure
from styne.model import ConstantTrend, SGLMM
from styne.parameter import Vector
from styne.statistics import (
    Data, Gaussian, IIDCovarianceMatrix, MaternCovariance1D, PoissonResponse,
    RadonNikodym, RegressionLikelihood,
)
from styne.utility.densityarithmetic import LogScalingWrapper
from styne.utility.grid import Grid


@dataclass(frozen=True)
class Settings:
    observations: int = 100
    lengthScale: float = 0.1
    smoothness: float = 2.5
    variance: float = 1.25
    intercept: float = 1.5
    truthResolution: int = 500
    resolution: int = 100
    coarseResolution: int = 20
    dataSeed: int = 42
    choleskyNugget: float = 1e-06
    finePCNStep: float = 0.1
    rootLength: int = 25
    rootBurnin: int = 6
    tempering: float = 0.75
    mldaTempering: float = 1.0
    gamma: float = 0.25
    mixtureGammas: tuple = (0.001, 0.01, 0.1, 1.0)
    mixtureWeights: tuple = (0.25, 0.25, 0.25, 0.25)
    iatLocations: int = 50
    displayPoints: int = 401
    replications: int = 3
    burnin: int = 50000
    samples: int = 100000
    thinning: int = 50
    chunk: int = 5000

    def components(self, method):
        return [dict(gamma=gamma, tau=self.tempering, weight=weight)
                for gamma, weight in zip(self.mixtureGammas, self.mixtureWeights)]


singleLevel = ("cholesky-mala", "dna-mala")
methodCodes = {"cholesky-mala": 1, "dna-mala": 2, "mlda": 3, "dart": 4,
               "dart-mixture": 5, "mlda-tempered": 6}


def generate_inputs(settings):
    """Sites, counts and the generating function, in the preprint's order.

    The generating coordinates are drawn first, so a change of N keeps the
    function and draws new sites and counts.
    """
    rng = np.random.default_rng(settings.dataSeed)
    truthGP = GaussianProcess.dna(MaternCovariance1D(
        settings.lengthScale, settings.smoothness, settings.variance),
        q=settings.truthResolution, d=1)
    coefficient = rng.standard_normal(truthGP.parameterDimension)
    sites = np.sort(rng.uniform(0.0, 1.0, settings.observations))
    siteEta = settings.intercept + np.asarray(
        truthGP.evaluate(coefficient, Grid(sites[:, None])))
    counts = rng.poisson(np.exp(siteEta)).astype(float)
    display = np.linspace(0.0, 1.0, settings.displayPoints)
    locations = np.linspace(0.0, 1.0, settings.iatLocations)
    return {
        "sites": sites, "counts": counts, "generatingCoefficient": coefficient,
        "siteEta": siteEta, "display": display,
        "displayEta": settings.intercept + np.asarray(
            truthGP.evaluate(coefficient, Grid(display[:, None]))),
        "locations": locations,
        "locationEta": settings.intercept + np.asarray(
            truthGP.evaluate(coefficient, Grid(locations[:, None]))),
    }

class Problem:
    """Targets, surrogate and read-outs of the fixed SGLMM on one backend.

    Covariance parameters on the backend place the GP weights, priors and
    therefore the chains there. Grids are bound once, outside any compiled
    function.
    """

    def __init__(self, settings, inputs, backendName="numpy"):
        self.settings = settings
        self.backend = get_backend(backendName)
        backend = self.backend
        covariance = MaternCovariance1D(
            settings.lengthScale, settings.smoothness,
            backend.asarray(settings.variance, dtype=np.float64))
        self.sites = Grid(np.asarray(inputs["sites"])[:, None])
        self.data = Data(1, np.asarray(inputs["sites"])[:, None])
        self.data.measurement = np.asarray(inputs["counts"], dtype=float)[:, None]
        trend = ConstantTrend(settings.intercept)
        self.gp = GaussianProcess.dna(covariance, q=settings.resolution, d=1)
        self.coarseGP = GaussianProcess.dna(
            covariance, q=settings.coarseResolution, d=1)
        self.choleskyGP = GaussianProcess.direct(
            self.sites, covariance, nugget=settings.choleskyNugget)
        self.split = DNACoarseFinePartition(self.gp, settings.coarseResolution, 1)
        fineDimension = self.split.rule.component_dimension(1)
        self.finePrior = Gaussian(
            IIDCovarianceMatrix(fineDimension, backend.asarray(1.0, dtype=np.float64)),
            Vector(backend.zeros(fineDimension, dtype=np.float64)))
        self.likelihood = RegressionLikelihood(
            self.data, SGLMM(self.gp, self.sites, trend=trend), PoissonResponse())
        self.choleskyLikelihood = RegressionLikelihood(
            self.data, SGLMM(self.choleskyGP, self.sites, trend=trend),
            PoissonResponse())
        self.target = RadonNikodym(self.gp.measure, self.likelihood)
        self.choleskyTarget = RadonNikodym(
            self.choleskyGP.measure, self.choleskyLikelihood)
        self.surrogate = RadonNikodym(self.coarseGP.measure, RegressionLikelihood(
            self.data, SGLMM(self.coarseGP, self.sites, trend=trend),
            PoissonResponse()))
        self.locations = Grid(np.asarray(inputs["locations"])[:, None])
        self.display = Grid(np.asarray(inputs["display"])[:, None])
        for gp in (self.gp, self.choleskyGP):
            gp.bind(self.locations)
            gp.bind(self.display)

    def gp_of(self, method):
        return self.choleskyGP if method == "cholesky-mala" else self.gp

    def target_of(self, method):
        return self.choleskyTarget if method == "cholesky-mala" else self.target

    def likelihood_of(self, method):
        return self.choleskyLikelihood if method == "cholesky-mala" else self.likelihood

    def start(self, method):
        """The prior mean, the preprint's start of every chain."""
        dimension = self.gp_of(method).parameterDimension
        return Vector(self.backend.zeros(dimension, dtype=np.float64))

    def readout(self, method):
        """eta at the IAT locations, intercept included."""
        gp, intercept = self.gp_of(method), self.settings.intercept

        def read(parameter):
            return intercept + gp.evaluate(parameter.coordinate, self.locations)
        return read

    def display_eta(self, method, coordinates):
        """eta on the display grid for saved coordinates, one row each."""
        gp = self.gp_of(method)
        return self.settings.intercept + np.asarray(
            gp.evaluate(self.backend.asarray(np.asarray(coordinates)), self.display))

    def coarse(self, parameter):
        return Vector(self.split.rule.extract(0, parameter.coordinate))

def multilevel_factory(problem, method, settings):
    """The MLDA or DART factory of ``method``, without root steps."""
    root = samplers.mala_root(problem.backend)
    factory = DARTFactory(root=root)
    factory.tempering = [settings.tempering]
    factory.penaltyMetric = [settings.gamma]
    factory.burnin = settings.rootBurnin
    factory.correctionType = "gaussian"
    factory.target = problem.target
    factory.surrogate = [problem.surrogate]
    factory.rootLength = [settings.rootLength]
    factory.partition = problem.split
    factory.finePrior = problem.finePrior
    factory.finePCNStep = settings.finePCNStep
    factory.diagnostics = DummyDiagnostics()
    return factory

def build_sampler(problem, method, steps, settings):
    """The constructed sampler of ``method`` with its tuned MALA steps.

    ``steps`` holds 'stepSize' for one MALA chain or root, and 'stepSizes'
    with one step per mixture component. Every mixture component sets its
    own gamma, tempering and root step, and the fixed weights are its own.
    """
    if method in singleLevel:
        factory = samplers.mala_root(problem.backend)
        factory.target = problem.target_of(method)
        factory.stepSize = steps["stepSize"]
        factory.diagnostics = DummyDiagnostics()
        return factory.create()
    if method in ("mlda", "mlda-tempered"):
        # The release MLDA partition draws the fine block independently. The
        # published experiment advances it by a pCN step in the joint proposal.
        root = samplers.mala_root(problem.backend)
        tau = settings.mldaTempering if method == "mlda" else settings.tempering
        root.target = (problem.surrogate if tau == 1.0 else RadonNikodym(
            problem.surrogate.reference, LogScalingWrapper(problem.surrogate.derivative, tau)))
        root.stepSize = steps["stepSize"]
        root.diagnostics = DummyDiagnostics()
        coarse = MLDAProposal(SurrogateTransitionMeasure(root.create(), settings.rootLength))
        fine = PCNProposal(problem.finePrior, settings.finePCNStep)
        proposal = PartitionedSurrogateProposal(problem.split, coarse, fine, problem.finePrior)
        return MetropolisHastings(problem.target, proposal, DummyDiagnostics())
    factory = multilevel_factory(problem, method, settings)
    if method == "dart-mixture":
        components = settings.components(method)
        stepSizes = steps["stepSizes"]
        if len(stepSizes) != len(components):
            raise ValueError("One root step per mixture component is required.")
        factory.root.stepSize = stepSizes[0]
        factory.components = [
            {"penaltyMetric": float(component["gamma"]),
             "tempering": float(component["tau"]), "stepSize": step}
            for component, step in zip(components, stepSizes)]
        factory.weights = [float(component["weight"]) for component in components]
    else:
        factory.root.stepSize = steps["stepSize"]
    return factory.create()

def chain_entropy(seedRoot, method, replication):
    return (seedRoot, 1, 2, methodCodes[method], 0, replication)
