"""Proposal scale, covariance and Fisher adaptation for Metropolis-Hastings."""
from typing import Any, NamedTuple

import numpy as np

from styne.backend import infer_backend
from styne.mcmc.adaptation import Adaptation
from styne.mcmc.method.mala import MALAProposal
from styne.mcmc.method.mrw import MRWProposal
from styne.mcmc.method.pcn import PCNProposal
from styne.statistics.covariance import (
    DenseCovarianceMatrix, IIDCovarianceMatrix, PrecisionCovarianceMatrix,
)
from styne.statistics.welford import FullCovarianceAccumulator


class RobbinsMonroState(NamedTuple):
    """Numerical scale history; pCN's upper log-scale bound is zero."""

    logScale: Any
    stepCount: Any
    maxLogScale: Any


class RobbinsMonroAdaptation(Adaptation):
    """Adapt IID MRW variance, pCN beta or MALA step size from mean acceptance.

    The log scale moves by (i + offset)^(-decay) (a - targetAcceptance).
    Each chain retains its own acceptance decision. Adaptation continues unless
    'stopAfter' is set; the final proposal scale is then retained automatically.
    """

    def __init__(self, targetAcceptance=0.3, offset=100, decay=0.6, stopAfter=None):
        if not np.isfinite(targetAcceptance) or not 0 < targetAcceptance < 1:
            raise ValueError("targetAcceptance must be finite and between 0 and 1.")
        if not np.isfinite(offset) or offset < 0:
            raise ValueError("offset must be finite and non-negative.")
        if not np.isfinite(decay) or not 0.5 < decay <= 1:
            raise ValueError("decay must be finite and in (0.5, 1].")
        if stopAfter is not None and (
                isinstance(stopAfter, bool) or not isinstance(stopAfter, int)
                or stopAfter < 0):
            raise ValueError("stopAfter must be a non-negative integer or None.")
        self._targetAcceptance = targetAcceptance
        self._offset = offset
        self._decay = decay
        self._stopAfter = stopAfter

    def initial_state(self, parameter, proposalMethod):
        if isinstance(proposalMethod, PCNProposal):
            initialScale, maxLogScale = proposalMethod.beta, 0.0
        elif isinstance(proposalMethod, MALAProposal):
            initialScale, maxLogScale = proposalMethod.stepSize, np.inf
        elif isinstance(proposalMethod, MRWProposal) and isinstance(
                proposalMethod.covariance, IIDCovarianceMatrix):
            covariance = proposalMethod.covariance
            initialScale = covariance.scaling * covariance.marginalVariance[0]
            maxLogScale = np.inf
        else:
            raise TypeError("Adaptation requires a MALA, an IID MRW or a pCN proposal.")
        backend = infer_backend(parameter.coordinate)
        metadata = backend.metadata(parameter.coordinate)
        scale, count, maximum = (
            backend.asarray(value, dtype=metadata.dtype, device=metadata.device)
            for value in (initialScale, 0, maxLogScale)
        )
        return RobbinsMonroState(backend.namespace.log(scale), count, maximum)

    def prepare_proposal(self, proposalMethod, state):
        scale = infer_backend(state.logScale).namespace.exp(state.logScale)
        if isinstance(proposalMethod, PCNProposal):
            return PCNProposal(proposalMethod.reference, scale)
        if isinstance(proposalMethod, MALAProposal):
            return proposalMethod.with_step_size(scale)
        return MRWProposal(IIDCovarianceMatrix(
            proposalMethod.covariance.dimension, scale
        ))

    def update_state(self, state, nextState, transitionData):
        backend = infer_backend(state.logScale)
        metadata = backend.metadata(state.logScale)
        one, zero = (
            backend.asarray(value, dtype=metadata.dtype, device=metadata.device)
            for value in (1.0, 0.0)
        )
        namespace = backend.namespace
        acceptance = namespace.mean(namespace.where(transitionData.outcome, one, zero))
        stepCount = state.stepCount + 1
        gain = (stepCount + self._offset) ** (-self._decay)
        logScale = namespace.minimum(
            state.logScale + gain * (acceptance - self._targetAcceptance),
            state.maxLogScale,
        )
        if self._stopAfter is not None:
            active = state.stepCount < self._stopAfter
            logScale = namespace.where(active, logScale, state.logScale)
            stepCount = namespace.where(active, stepCount, state.stepCount)
        return RobbinsMonroState(logScale, stepCount, state.maxLogScale)


def validate_interval(interval):
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise ValueError("interval must be a positive integer.")


def identity_factor(parameter):
    metadata = parameter.backendMetadata
    return parameter.backend.eye(parameter.dimension, dtype=metadata.dtype,
                                 device=metadata.device)


class FullCovarianceAdaptationState(NamedTuple):
    """Empirical moments and the retained proposal covariance."""

    moments: Any
    covariance: Any

    @property
    def cholFactor(self):
        return self.covariance.to_cholesky()


class FullCovarianceAdaptation(Adaptation):
    """Learn one MRW or MALA chain's covariance at scheduled updates.

    Every retained position updates the moments, including rejection repeats.
    After at least two observations, every 'interval'-th transition replaces
    the proposal covariance by the sample covariance plus 'nugget * I'.
    MALA keeps its step size and starts from identity unless C is supplied.
    Adaptation continues until the sampler's optional 'freeze_adaptation'.
    """

    def __init__(self, interval=10, nugget=0.01):
        validate_interval(interval)
        if not np.isfinite(nugget) or nugget <= 0:
            raise ValueError("nugget must be finite and positive.")
        self._interval = interval
        self._nugget = nugget

    def initial_state(self, parameter, proposalMethod):
        if not isinstance(proposalMethod, (MRWProposal, MALAProposal)):
            raise TypeError("Covariance adaptation requires a MALA or an MRW proposal.")
        moments = FullCovarianceAccumulator.initial_record(parameter.coordinate)
        if proposalMethod.covariance is None:
            factor = identity_factor(parameter)
        else:
            factor = proposalMethod.covariance.to_cholesky()
            backend = infer_backend(parameter.coordinate, factor)
            metadata = backend.metadata(parameter.coordinate)
            factor = backend.asarray(factor, dtype=metadata.dtype, device=metadata.device)
        covariance = DenseCovarianceMatrix.from_cholesky(factor)
        return FullCovarianceAdaptationState(moments, covariance)

    def prepare_proposal(self, proposalMethod, state):
        if isinstance(proposalMethod, MALAProposal):
            return proposalMethod.with_covariance(state.covariance)
        return MRWProposal(state.covariance)

    def update_state(self, state, nextState, transitionData):
        moments = FullCovarianceAccumulator.update_record(
            state.moments, nextState.parameter.coordinate,
        )
        backend = infer_backend(moments.m2)
        metadata = backend.metadata(moments.m2)
        due = (moments.nData >= 2) & (moments.nData % self._interval == 0)

        def refactor(operand):
            nData, m2, _ = operand
            denominator = backend.asarray(
                nData - 1,
                dtype=metadata.dtype, device=metadata.device,
            )
            covariance = m2 / denominator
            return DenseCovarianceMatrix(covariance, nugget=self._nugget)

        # A conditional keeps Cholesky inside the scheduled branch under JAX.
        covariance = backend.cond(
            due, refactor, lambda operand: operand[2],
            (moments.nData, moments.m2, state.covariance),
        )
        return FullCovarianceAdaptationState(moments, covariance)


class FisherState(NamedTuple):
    """Damped score sum and the precision at the last scheduled update."""

    count: Any
    dampedSum: Any
    precision: DenseCovarianceMatrix


class MALAFisherAdaptation(Adaptation):
    """Use C = n (sum gg^T + damping I)^-1 for one MALA chain.

    Each retained position contributes its log target gradient g. Start
    from identity and refresh the precision factor every 'interval' steps.

    M. K. Titsias (2023), Optimal Preconditioning and Fisher Adaptive
    Langevin Sampling, NeurIPS 36, Section 4, equations (8)–(9).
    https://arxiv.org/abs/2305.14442

    This uses the direct score estimate at its natural scale. Algorithm 1
    in the paper uses score increments and trace normalisation.
    """

    def __init__(self, interval=25, damping=10.0):
        validate_interval(interval)
        if not np.isfinite(damping) or damping <= 0:
            raise ValueError("damping must be finite and positive.")
        self._interval = interval
        self._damping = damping

    def initial_state(self, parameter, proposalMethod):
        if not isinstance(proposalMethod, MALAProposal):
            raise TypeError("Fisher adaptation requires a MALA proposal.")
        if parameter.coordinate.ndim != 1 or parameter.dimension == 0:
            raise ValueError("Expected a non-empty one-dimensional observation.")
        identity = identity_factor(parameter)
        count = parameter.backend.asarray(0, dtype='int32',
                                          device=parameter.backendMetadata.device)
        return FisherState(count, self._damping * identity,
                           DenseCovarianceMatrix.from_cholesky(identity))

    def prepare_proposal(self, proposalMethod, state):
        # Share the precision factor so sampling needs only triangular solves.
        return proposalMethod.with_covariance(PrecisionCovarianceMatrix(state.precision))

    def update_state(self, state, nextState, transitionData):
        backend = nextState.parameter.backend
        gradients = transitionData.auxiliary
        # A rejection contributes the current score again. MALA evaluated both.
        score = backend.namespace.where(
            transitionData.outcome,
            gradients['proposedGradient'], gradients['currentGradient'],
        )
        count = state.count + 1
        dampedSum = state.dampedSum + score[:, None] * score[None, :]

        def refactor(operand):
            total, n, _ = operand
            metadata = backend.metadata(total)
            n = backend.asarray(n, dtype=metadata.dtype, device=metadata.device)
            return DenseCovarianceMatrix(total / n)

        precision = backend.cond(
            count % self._interval == 0, refactor, lambda operand: operand[2],
            (dampedSum, count, state.precision),
        )
        return FisherState(count, dampedSum, precision)
