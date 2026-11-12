"""MALA factory used by the two spatial-count experiments."""
from styne.mcmc.method.mala import MALAFactory, MetropolisAdjustedLangevinAlgorithm


class TargetGradientMALAFactory(MALAFactory):
    """MALA whose gradient is its own target's explicit gradient.

    A localised root target changes with every outer state. The sampler
    then rebinds a gradient bound to its previous target, so on NumPy each
    root step uses the gradient of the density localised at the current
    outer state, as automatic differentiation does on JAX.
    """

    def _create_sampler(self) -> MetropolisAdjustedLangevinAlgorithm:
        return MetropolisAdjustedLangevinAlgorithm(
            self._target, self._stepSize, self._diagnostics, self._acceptance,
            rng=self.rng, gradient=self._target.evaluate_log_gradient,
        )

def mala_root(backend):
    """The MALA root factory of ``backend``, differentiated or explicit."""
    if backend.capabilities.automaticDifferentiation:
        return MALAFactory()
    return TargetGradientMALAFactory()
