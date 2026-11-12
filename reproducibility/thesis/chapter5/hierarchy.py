"""The fixed-variance hierarchical Poisson experiment for Figure 5.4."""
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from reproducibility.thesis.chapter5 import samplers
from reproducibility.thesis.chapter5.spatial_data import defaultScenarios
from styne.backend import get_backend
from styne.gp import DNACoarseFinePartition, GaussianProcess
from styne.mcmc.diagnostics import DummyDiagnostics
from styne.mcmc.localised import LocalisedSurrogateDensity
from styne.mcmc.method.dart import DARTFactory
from styne.mcmc.method.mrw import MetropolisedRandomWalk
from styne.mcmc.transition import EvaluatedState, parameter_of
from styne.model import ConstantTrend, SGLMM
from styne.parameter import BlockParameter, Vector
from styne.statistics import (
    Data, DiagonalCovarianceMatrix, IIDCovarianceMatrix, MaternCovariance2D,
    MaternRangePCPrior, PoissonResponse, RadonNikodym, RegressionLikelihood,
    SGLMMHyperConditionalDensity, SGLMMLatentConditional,
)
from styne.utility.grid import Grid


@dataclass(frozen=True)
class Settings:
    observations: int = 1024
    intercept: float = 0.5
    variance: float = 0.75
    truthResolution: int = 500
    dataSeed: int = 42
    scenarios: tuple = ('smooth', 'rough')
    displayResolution: int = 100
    finePCNStep: float = 0.1
    tempering: float = 0.9
    rootLength: int = 8
    rootBurnin: int = 2
    mixtureGammas: tuple = (0.0005, 0.0015, 0.005, 0.015, 0.05)
    mixtureWeights: tuple = None
    metric: str = 'isotropic'
    pcPrior: tuple = (0.0258, 0.15, 1.5, 0.15)
    covarianceVariance: float = 0.01
    covarianceAcceptance: float = 0.3
    adaptationOffset: float = 100.0
    adaptationDecay: float = 0.6
    replications: int = 3
    burnin: int = 30000
    samples: int = 200000
    chunk: int = 1000
    drawThinning: int = 200
    drawPrecision: str = 'float32'
    resolution: dict = field(default_factory=lambda: {'rough': 338, 'smooth': 63})
    coarseResolution: dict = field(default_factory=lambda: {'rough': 28, 'smooth': 12})


scenarioCodes = {"smooth": 0, "rough": 1}
rootSteps = {
    "smooth": (0.13215808895645087, 0.14330125702369628, 0.14330125702369628, 0.14330125702369628, 0.1376169330907679),
    "rough": (0.19809567785503387, 0.19809567785503387, 0.1941269974998335, 0.19809567785503387, 0.19809567785503387),
}


class AdaptationState(NamedTuple):
    """Chain state of a warm-up with the log scales and the step count."""

    chainState: Any
    logScales: Any
    stepCount: Any

    @property
    def parameter(self):
        return parameter_of(self.chainState)


class FixedRangeConditional(SGLMMHyperConditionalDensity):
    """The release conditional specialised to the single sampled log-range."""

    def __init__(self, prior, gp, model, likelihood, latent, fixedSigma):
        super().__init__(prior, gp, model, likelihood, latent)
        self._fixedSigma = fixedSigma

    @property
    def domainDimension(self):
        return 1

    def condition(self, state):
        return type(self)(self._pcPrior, self._gp, self._model, self._likelihood,
                          state.block(0), self._fixedSigma)

    def evaluate_log(self, parameter, normalised=False):
        logRange = parameter.coordinate
        length = np.exp(logRange)
        prior = self._pcPrior.evaluate_log(Vector(length))
        try:
            eta = self._model_at(length[0], self._fixedSigma)(self._latentState)
        except np.linalg.LinAlgError:
            return -np.inf
        return prior + self._likelihood.response.log_likelihood(
            self._likelihood.data.measurement, eta) + np.sum(logRange)


@dataclass(frozen=True)
class JointState:
    """The joint parameter, the latent state under its covariance parameters
    and the latent sampler conditioned on them."""

    parameter: Any
    latent: Any
    sampler: Any


class Problem:
    """Templates of the conditional targets of one smoothness, on NumPy."""

    def __init__(self, settings, name, inputs, resolution):
        self.settings = settings
        self.name = name
        scenario = defaultScenarios[name]
        self.scenario = scenario
        self.fixedSigma = float(np.sqrt(settings.variance))
        self.backend = get_backend("numpy")
        self.resolution = int(resolution)
        self.coarseResolution = int(settings.coarseResolution[name])
        covariance = MaternCovariance2D(scenario.lengthStart, scenario.smoothness,
                                        self.fixedSigma ** 2)
        count = settings.observations
        sites = np.asarray(inputs[name + "-sites"])[:count]
        self.sites = Grid(sites)
        self.data = Data(1, sites)
        self.data.measurement = np.asarray(inputs[name + "-counts"])[:count, None]
        trend = ConstantTrend(settings.intercept)
        self.gp = GaussianProcess.dna(covariance, q=self.resolution, d=2)
        self.coarseGP = GaussianProcess.dna(covariance, q=self.coarseResolution, d=2)
        self.split = DNACoarseFinePartition(self.gp, self.coarseResolution, 2)
        self.finePrior = self.split.fine_measure()
        self.model = SGLMM(self.gp, self.sites, trend=trend)
        self.likelihood = RegressionLikelihood(self.data, self.model, PoissonResponse())
        target = RadonNikodym(self.gp.measure, self.likelihood)
        surrogate = RadonNikodym(self.coarseGP.measure, RegressionLikelihood(
            self.data, SGLMM(self.coarseGP, self.sites, trend=trend), PoissonResponse()))
        template = LocalisedSurrogateDensity(
            self.metric(settings.mixtureGammas[0], self.coarseGP), settings.tempering,
            surrogate)
        self.latentTemplate = SGLMMLatentConditional(
            target, self.gp, coarseGP=self.coarseGP, partition=self.split,
            finePrior=self.finePrior, localisedDensity=template)
        self.prior = MaternRangePCPrior(*settings.pcPrior[:2])
        self.hyperTemplate = FixedRangeConditional(
            self.prior, self.gp, self.model, self.likelihood, None, self.fixedSigma)
        self.display = Grid(np.asarray(inputs["display"]))

    def gp_at(self, hyper):
        """The fine GP under the covariance of the log parameters ``hyper``."""
        hyper = np.asarray(hyper, dtype=float).reshape(-1)
        return self.gp.with_covariance_function(MaternCovariance2D(
            np.exp(hyper[0]), self.scenario.smoothness, self.fixedSigma ** 2))

    def metric(self, gamma, coarseGP):
        """The localisation metric at precision ``gamma`` for ``coarseGP``."""
        if self.settings.metric == "isotropic":
            return float(gamma)
        weights = coarseGP.expansion.spectralWeights
        return DiagonalCovarianceMatrix(weights * weights, float(gamma))

    def start(self, entropy):
        """A prior draw of the coordinates and the preprint's covariance start."""
        rng = np.random.default_rng(list(entropy))
        latent = Vector(rng.standard_normal(self.gp.parameterDimension))
        hyper = Vector(np.log([self.scenario.lengthStart]))
        return BlockParameter([latent, hyper])

    def conditioned(self, parameter):
        # Only log range is sampled. The release GP conditional takes both
        # log covariance parameters, including the fixed log standard deviation.
        hyper = Vector(np.array([parameter.block(1).coordinate[0], np.log(self.fixedSigma)]))
        return self.latentTemplate.condition(BlockParameter([parameter.block(0), hyper]))

    def latent_sampler(self, conditioned, stepSizes):
        """DART (mixture) on the latent block at the conditioned covariance."""
        settings = self.settings
        factory = DARTFactory(root=samplers.TargetGradientMALAFactory())
        factory.target = conditioned.density
        factory.surrogate = [conditioned.localisedDensity.surrogateDensity]
        factory.rootLength = [settings.rootLength]
        factory.burnin = settings.rootBurnin
        factory.tempering = [settings.tempering]
        factory.correctionType = "gaussian"
        factory.partition = self.split
        factory.finePrior = conditioned.finePrior
        factory.finePCNStep = settings.finePCNStep
        factory.penaltyMetric = [self.metric(settings.mixtureGammas[0],
                                             conditioned.coarseGP)]
        factory.root.stepSize = stepSizes[0]
        factory.components = [
            {"penaltyMetric": self.metric(gamma, conditioned.coarseGP),
             "stepSize": step}
            for gamma, step in zip(settings.mixtureGammas, stepSizes)]
        factory.weights = None if settings.mixtureWeights is None \
            else list(settings.mixtureWeights)
        factory.diagnostics = DummyDiagnostics()
        return factory.create()

    def eta(self, parameter, grid):
        """eta on ``grid`` for a joint parameter, under its own covariance."""
        latent, hyper = np.split(np.asarray(parameter), [self.gp.parameterDimension])
        return self.settings.intercept + np.asarray(
            self.gp_at(hyper).evaluate(latent, grid))


class HierarchicalSampler:
    """One sweep: the latent update, then the covariance random walk."""

    def __init__(self, problem, stepSizes, variance):
        self._problem = problem
        self._stepSizes = list(stepSizes)
        self._variance = float(variance)

    @property
    def variance(self) -> float:
        return self._variance

    def with_variance(self, variance):
        return HierarchicalSampler(self._problem, self._stepSizes, variance)

    def initial_state(self, parameter):
        if isinstance(parameter, JointState):
            return parameter
        sampler = self._problem.latent_sampler(
            self._problem.conditioned(parameter), self._stepSizes)
        return JointState(parameter, sampler.initial_state(parameter.block(0)), sampler)

    def step(self, state, rng):
        problem = self._problem
        latent, latentRecord, rng = state.sampler.step(state.latent, rng)
        hyper = state.parameter.block(1)
        joint = BlockParameter([latent.parameter, hyper])
        hyperTarget = problem.hyperTemplate.condition(joint)
        walk = MetropolisedRandomWalk(
            hyperTarget,
            IIDCovarianceMatrix(hyperTarget.domainDimension, self._variance),
            DummyDiagnostics())
        # The current covariance state's log density is the PC prior, the
        # Jacobian and the latent state's stored likelihood at that state.
        current = EvaluatedState(hyper, problem.prior.evaluate_log(
            Vector(np.exp(hyper.coordinate))) + np.sum(hyper.coordinate)
            + latent.logDensity)
        moved, hyperRecord, rng = walk.step(current, rng)
        sampler = state.sampler
        if bool(hyperRecord.outcome):
            joint = BlockParameter([latent.parameter, moved.parameter])
            sampler = problem.latent_sampler(problem.conditioned(joint), self._stepSizes)
            latent = sampler.initial_state(latent.parameter)
        record = {"latent": latentRecord, "hyper": hyperRecord}
        return JointState(joint, latent, sampler), record, rng


class HierarchicalWarmup:
    """Robbins-Monro adaptation of the covariance random-walk variance.

    After each sweep the log variance moves by (i + offset)^(-decay) times
    the difference between the covariance acceptance and its target.
    """

    def __init__(self, sampler, targetAcceptance, offset, decay):
        self._sampler = sampler
        self._target = targetAcceptance
        self._offset = offset
        self._decay = decay

    @property
    def sampler(self):
        return self._sampler

    def initial_state(self, parameter):
        return AdaptationState(self._sampler.initial_state(parameter),
                               np.log([self._sampler.variance]), 0.0)

    def step(self, state, rng):
        sampler = self._sampler.with_variance(float(np.exp(state.logScales[0])))
        chainState, record, rng = sampler.step(state.chainState, rng)
        stepCount = state.stepCount + 1
        gain = (stepCount + self._offset) ** (-self._decay)
        logScales = state.logScales + gain * (
            float(bool(record["hyper"].outcome)) - self._target)
        return AdaptationState(chainState, logScales, stepCount), record, rng

    def freeze(self, state):
        return self._sampler.with_variance(float(np.exp(state.logScales[0])))

def chain_entropy(seedRoot, name, replication):
    return (seedRoot, 3, 2, 5, scenarioCodes[name], replication)

def start_entropy(seedRoot, name, replication):
    return (seedRoot, 3, 4, 5, scenarioCodes[name], replication)
