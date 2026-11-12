"""Explicit importance-corrected MRW roots for the new 2D campaign.

The caller supplies a separately calibrated root step. Localisation settings
come unchanged from the reviewed design; this module performs no calibration.
"""
import numpy as np

from styne.mcmc.diagnostics import DummyDiagnostics
from styne.mcmc.localised import LocalisedSurrogateTransitionMeasure
from styne.mcmc.method.dart import DART, DARTFactory
from styne.mcmc.method.ratio import NormalisingRatioEstimator
from styne.statistics.covariance import IIDCovarianceMatrix
from reproducibility.thesis.chapter4 import design


class MultilevelImportanceDARTFactory(DARTFactory):
    """Use the experiment's importance correction at each localised level."""

    def _level_sampler(self, target, measure, level):
        if not isinstance(measure, LocalisedSurrogateTransitionMeasure):
            return super()._level_sampler(target, measure, level)
        burnin = self.level_burnin(level - 1)
        correction = NormalisingRatioEstimator(burnin, self.thinning, "importance")
        return DART(target, measure, self._subDiagnostics(), burnin, self.thinning,
                    correction=correction, rng=self.rng)


def build_dart(target, fine, coarse, setting, method, root_step, backend=None):
    if method not in ('dart', 'dart-mixture', 'dart-multilevel'):
        raise ValueError('Expected a DART campaign method.')
    steps = list(root_step) if method == 'dart-mixture' else [root_step]
    if (not steps or any(not np.isfinite(step) or step <= 0 for step in steps)
            or (method == 'dart-mixture' and len(steps) != len(setting.mixtureGammas))):
        raise ValueError('A positive separately calibrated MRW root step is required.')
    factory = MultilevelImportanceDARTFactory(root='mrw') if method == 'dart-multilevel' else DARTFactory(root='mrw')
    factory.target = target
    factory.surrogate = [coarse, fine] if method == 'dart-multilevel' else [fine]
    factory.correctionType = 'importance'
    factory.diagnostics = DummyDiagnostics()
    def covariance(step):
        variance = step ** 2
        if backend is not None:
            variance = backend.asarray(variance, dtype=np.float64)
        return IIDCovarianceMatrix(target.domainDimension, variance)
    factory.root.proposalCovariance = covariance(steps[0])
    if method == 'dart-multilevel':
        factory.penaltyMetric = list(setting.multilevelGammas or (setting.gamma, setting.gamma))
        factory.tempering = list(design.multilevelTempering)
        factory.rootLength = list(design.multilevelRootLengths)
        factory.burnin = list(setting.multilevelBurnin)
    else:
        factory.penaltyMetric = [setting.gamma]
        factory.tempering = [design.tempering]
        factory.rootLength = [design.rootLength]
        factory.burnin = [design.rootLength // 4]
        if method == 'dart-mixture':
            taus = setting.mixtureTemperings or (design.tempering,) * len(setting.mixtureGammas)
            factory.components = [{'penaltyMetric': gamma, 'tempering': tau,
                                   'proposalCovariance': covariance(step)}
                                  for gamma, tau, step in zip(setting.mixtureGammas, taus, steps)]
            factory.weights = [1.] * len(factory.components)
    return factory.create()
