"""styne samplers of the Chapter 4 experiments.

Every transition of a tested method is styne's: MRW, MALA, DART, DART
(mixture) and DART (multilevel) come from styne's factories, the exact
Gaussian DART proposals of the logistic experiment are styne's
GaussianDARTProposal and MixtureProposal inside its MetropolisHastings.
The DART roots run pCN preconditioned against the localisation penalty.
"""
import numpy as np

from styne.mcmc.diagnostics import DummyDiagnostics
from styne.mcmc.method.dart import DARTFactory, GaussianDARTProposal
from styne.mcmc.method.mala import MALAFactory
from styne.mcmc.method.mlda import MLDAFactory
from styne.mcmc.method.mrw import MRWFactory
from styne.mcmc.metropolishastings import MetropolisHastings
from styne.mcmc.mixture import Mixture
from styne.parameter.vector import Vector
from styne.statistics.covariance import DenseCovarianceMatrix, IIDCovarianceMatrix
from styne.statistics.gaussian import Gaussian, GaussianDensity

from reproducibility.thesis.chapter4 import design


def mrw(target, step, backend=None):
    """Random walk with proposal covariance step^2 I on ``backend``, NumPy by default."""
    variance = step ** 2 if backend is None else backend.asarray(
        step ** 2, dtype=np.float64)
    factory = MRWFactory()
    factory.target = target
    factory.proposalCovariance = IIDCovarianceMatrix(target.domainDimension, variance)
    factory.diagnostics = DummyDiagnostics()
    return factory.create()


def mala(target, step):
    """MALA with styne's step size h, proposing x + h^2/2 grad log pi(x) + h xi."""
    factory = MALAFactory()
    factory.target = target
    factory.stepSize = step
    factory.gradient = target.evaluate_log_gradient
    factory.diagnostics = DummyDiagnostics()
    return factory.create()


def dart_factory(target, surrogates, estimator="gaussian"):
    """A DART factory with pCN roots preconditioned against the penalty."""
    factory = DARTFactory(root="pcn")
    factory.target = target
    factory.surrogate = list(surrogates)
    factory.penaltyReference = True
    factory.correctionType = estimator
    factory.diagnostics = DummyDiagnostics()
    return factory


def dart(target, surrogate, gamma, beta, estimator="gaussian",
         tempering=design.tempering):
    """DART at localisation ``gamma`` with a length-20 root."""
    factory = dart_factory(target, [surrogate], estimator)
    factory.penaltyMetric = [gamma]
    factory.tempering = [tempering]
    factory.rootLength = [design.rootLength]
    factory.burnin = [design.rootLength // 4]
    factory.root.beta = beta
    return factory.create()


def dart_mixture(target, surrogate, gammas, betas, estimator="gaussian",
                 temperings=None):
    """DART (mixture), equal weights over component (tau, gamma, beta).

    Each transition draws one localisation, runs that component's root once
    and applies that component's correction.
    """
    if len(gammas) != len(betas) or not gammas:
        raise ValueError("DART mixture needs one beta per component.")
    if temperings is not None and (len(temperings) != len(gammas) or
                                   any(not 0 < tau <= 1 for tau in temperings)):
        raise ValueError("DART mixture needs one valid tau per component.")
    factory = dart_factory(target, [surrogate], estimator)
    factory.tempering = [design.tempering]
    factory.rootLength = [design.rootLength]
    factory.burnin = [design.rootLength // 4]
    factory.root.beta = betas[0]
    factory.components = [
        {"penaltyMetric": gamma, "beta": beta, "tempering": tau}
        for gamma, beta, tau in zip(
            gammas, betas,
            (design.tempering,) * len(gammas) if temperings is None else temperings)]
    factory.weights = [1.0] * len(gammas)
    return factory.create()


def dart_multilevel(target, surrogate, gamma, beta, burnin, coarseSurrogate=None):
    """DART (multilevel), the same surrogate and localisation at both levels.

    The intermediate chain targets tau = 1/2 and proposes from length-20 roots
    at tau = 1/4. It runs 10 transitions per outer proposal. Both levels use
    the Gaussian estimator and discard ``burnin`` root states per level.
    """
    factory = dart_factory(target, [surrogate if coarseSurrogate is None
                                    else coarseSurrogate, surrogate])
    factory.penaltyMetric = list(gamma) if isinstance(gamma, (tuple, list)) else [gamma, gamma]
    factory.tempering = list(design.multilevelTempering)
    factory.rootLength = list(design.multilevelRootLengths)
    factory.burnin = list(burnin)
    factory.root.beta = beta
    return factory.create()


def multimodal(method, target, surrogate, setting, estimator="gaussian",
               backend=None):
    """The sampler of ``method`` with the parameters of ``setting``."""
    if method == "mrw":
        if setting.mrwStep is None or not np.isfinite(setting.mrwStep) \
                or setting.mrwStep <= 0:
            raise ValueError("Multimodal MRW needs a calibrated positive step.")
        return mrw(target, setting.mrwStep, backend)
    if method == "mala":
        return mala(target, setting.malaStep)
    if method == "dart":
        return dart(target, surrogate, setting.gamma, setting.beta, estimator)
    if method == "dart-mixture":
        return dart_mixture(target, surrogate, setting.mixtureGammas,
                            setting.mixtureBetas, estimator,
                            setting.mixtureTemperings)
    if method == "dart-multilevel":
        return dart_multilevel(target, surrogate,
                               setting.multilevelGammas or setting.gamma,
                               setting.multilevelBeta,
                               setting.multilevelBurnin)
    raise ValueError("Unknown multimodal method: " + repr(method))


def laplace_approximation(mapCoordinate, hessian, tempering, backend):
    """The tempered Laplace surrogate N(x_MAP, (tau B)^-1) on ``backend``."""
    return Gaussian(
        DenseCovarianceMatrix(backend.asarray(np.linalg.inv(tempering * hessian))),
        Vector(backend.asarray(np.asarray(mapCoordinate, dtype=float))),
    )


def exact_dart(target, approximation, gamma):
    """Ideal DART with a scalar or covariance-container precision metric.

    A scalar denotes gamma I. A CovarianceMatrix container holds the
    penalty precision itself, as in GaussianDARTProposal.
    """
    return MetropolisHastings(
        target, GaussianDARTProposal(approximation, gamma),
        DummyDiagnostics(),
    )


def exact_dart_mixture(target, approximation, gammas):
    """DART (mixture) of exact Gaussian DART proposals with equal weights."""
    return Mixture([exact_dart(target, approximation, float(gamma)) for gamma in gammas])


def mlda(target, mapCoordinate, hessian, rootStep, rootLength, backend):
    """MLDA with an MRW root on the untempered Laplace surrogate.

    The root covariance is rootStep^2/d B^-1.
    """
    dimension = hessian.shape[0]
    covariance = np.linalg.inv(hessian)
    factory = MLDAFactory(root="mrw")
    factory.target = target
    factory.surrogate = [GaussianDensity(
        DenseCovarianceMatrix(backend.asarray(covariance)),
        Vector(backend.asarray(np.asarray(mapCoordinate, dtype=float))),
    )]
    factory.rootLength = [rootLength]
    factory.root.proposalCovariance = DenseCovarianceMatrix(
        backend.asarray(rootStep ** 2 / dimension * covariance)
    )
    factory.diagnostics = DummyDiagnostics()
    return factory.create()
