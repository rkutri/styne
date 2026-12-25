from typing import Optional
from numpy.random import Generator

import numpy as np

from styne.backend import infer_backend
from styne.mcmc.proposal import ProposalMethod
from styne.mcmc.metropolishastings import MetropolisHastings
from styne.mcmc.acceptance import AcceptanceProbability
from styne.mcmc.factory import MHFactory
from styne.parameter.parameter import Parameter


class MALAProposal(ProposalMethod):
    """
    Langevin proposal for MALA.

    Given step size h and L L^T = C, the proposal from state x is

        z = x + (h^2 / 2) * C grad log pi(x) + h L xi,   xi ~ N(0, I)

    Both Gaussian densities use the same C. The transition records the
    two gradients for adaptation.

    Parameters
    ----------
    dim : int
        Dimension of the state space.
    stepSize : float or backend scalar
        Step size h, giving a noise covariance of h^2 C.
    logGradientCallable : callable
        Maps a Parameter to the gradient of the log target density
        (as an ndarray).
    logDensityCallable : callable, optional
        Log target density for automatic differentiation.
    covariance : CovarianceMatrix, optional
        Positive definite preconditioner C. Defaults to the identity.
    """

    def __init__(
            self, dim, stepSize, logGradientCallable=None,
            logDensityCallable=None, *, covariance=None):
        if logGradientCallable is not None \
                and not callable(logGradientCallable):
            raise TypeError("MALA gradient must be callable.")
        if logGradientCallable is None and not callable(logDensityCallable):
            raise TypeError(
                "MALA requires a log density or explicit gradient."
            )
        if covariance is not None and covariance.dimension != dim:
            raise ValueError("MALA covariance must match the target dimension.")
        self._dim = dim
        self._h = stepSize
        self._h2 = self._h * self._h
        self._logGradient = logGradientCallable
        self._logDensity = logDensityCallable
        self._covariance = covariance

    @property
    def stepSize(self):
        return self._h

    @property
    def covariance(self):
        return self._covariance

    def with_step_size(self, stepSize):
        return type(self)(self._dim, stepSize, self._logGradient, self._logDensity,
                          covariance=self._covariance)

    def with_covariance(self, covariance):
        return type(self)(self._dim, self._h, self._logGradient, self._logDensity,
                          covariance=covariance)

    def for_target(self, target, previous):
        gradient, logDensity = self._logGradient, self._logDensity
        if getattr(gradient, "__self__", None) is previous:
            gradient = target.evaluate_log_gradient
        if getattr(logDensity, "__self__", None) is previous:
            logDensity = target.evaluate_log
        if gradient is self._logGradient and logDensity is self._logDensity:
            return self
        return type(self)(target.domainDimension, self._h, gradient, logDensity,
                          covariance=self._covariance)

    def _gradient(self, state):
        if self._logGradient is not None:
            return self._logGradient(state)
        backend = infer_backend(state.coordinate)
        if not backend.capabilities.automaticDifferentiation:
            raise ValueError("MALA requires gradient for the NumPy backend.")
        namespace = backend.namespace
        return backend.grad(
            lambda coordinate: namespace.sum(
                self._logDensity(state.with_coordinate(coordinate))
            )
        )(state.coordinate)

    def _drift(self, state: Parameter, gradient=None):
        if gradient is None:
            gradient = self._gradient(state)
        if self._covariance is not None:
            gradient = self._covariance.apply(gradient)
        return state.coordinate + 0.5 * self._h2 * gradient

    def propose(self, state: Parameter, rng):
        currentGradient = self._gradient(state)
        driftVector = self._drift(state, currentGradient)
        backend = infer_backend(state.coordinate)
        metadata = backend.metadata(state.coordinate)
        noise, nextRng = backend.normal(
            rng, state.coordinate.shape,
            dtype=metadata.dtype, device=metadata.device,
        )
        covariance = self._covariance
        jump = noise if covariance is None else covariance.apply_chol_factor(noise)
        proposal = state.with_coordinate(driftVector + self._h * jump)
        proposedGradient = self._gradient(proposal)
        # The forward Gaussian density only needs the drawn noise.
        namespace = backend.namespace
        reverse = state.coordinate - self._drift(proposal, proposedGradient)
        reverseNorm = (namespace.sum(reverse * reverse, axis=-1) if covariance is None
                       else covariance.dual_quadratic_form(reverse))
        logCorrection = (
            0.5 * namespace.sum(noise * noise, axis=-1)
            - 0.5 / self._h2 * reverseNorm
        )
        return self.record(
            state, proposal, logCorrection,
            currentGradient=currentGradient, proposedGradient=proposedGradient,
        ), nextRng


class MetropolisAdjustedLangevinAlgorithm(MetropolisHastings):
    """
    Metropolis-Adjusted Langevin Algorithm (MALA).

    Uses a Langevin-diffusion-inspired proposal with a Metropolis-Hastings
    correction to ensure the correct stationary distribution.

    Parameters
    ----------
    targetDensity : DensityInterface
        Target density. JAX and PyTorch differentiate 'evaluate_log'.
        NumPy execution requires an explicit 'gradient' callable.
    stepSize : float
        Step size h. The initial proposal has noise covariance h^2 I.
    diagnostics : ChainDiagnostics
        Tracks transition statistics.
    """
    name = "MALA"

    def __init__(self, targetDensity, stepSize, diagnostics,
                 acceptance: AcceptanceProbability = None,
                 rng: Optional[Generator] = None, gradient=None, *, adaptation=None):

        proposalMethod = MALAProposal(
            targetDensity.domainDimension,
            stepSize,
            gradient,
            targetDensity.evaluate_log,
        )
        super().__init__(targetDensity, proposalMethod, diagnostics,
                         acceptance=acceptance, rng=rng, adaptation=adaptation)


class MALAFactory(MHFactory):
    """Factory for constructing 'MetropolisAdjustedLangevinAlgorithm' instances."""

    def __init__(self):
        super().__init__()
        self._stepSize = None
        self._acceptance: AcceptanceProbability = None
        self._gradient = None

    @property
    def gradient(self):
        return self._gradient

    @gradient.setter
    def gradient(self, value):
        if value is not None and not callable(value):
            raise TypeError("MALA gradient must be callable.")
        self._gradient = value

    @property
    def stepSize(self) -> float:
        return self._stepSize

    @stepSize.setter
    def stepSize(self, h: float):
        if not np.isscalar(h):
            raise TypeError("MALA stepSize must be a scalar.")
        self._stepSize = float(h)

    @property
    def acceptance(self) -> AcceptanceProbability:
        return self._acceptance

    @acceptance.setter
    def acceptance(self, strategy: AcceptanceProbability):
        self._acceptance = strategy

    def _validate(self) -> None:
        super()._validate()

        if self._stepSize is None:
            raise ValueError("MALA stepSize not set.")
        if not np.isfinite(self._stepSize):
            raise ValueError("MALA stepSize must be finite.")
        if self._stepSize <= 0.0:
            raise ValueError(f"Invalid MALA stepSize: {self._stepSize}")

    def _create_sampler(self) -> MetropolisAdjustedLangevinAlgorithm:
        return MetropolisAdjustedLangevinAlgorithm(
            self._target, self._stepSize, self._diagnostics, self._acceptance,
            rng=self.rng, gradient=self._gradient,
        )
