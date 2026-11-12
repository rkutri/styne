"""Gaussian-mixture targets and surrogates of the Chapter 4 experiments.

The targets are analytic benchmark definitions, written as one vectorised
density on any styne backend, so that compiled chains evaluate them at the
cost of a few array operations. The samplers that act on them are styne's.
Q0 checks each density against styne's GaussianMixtureDensity. The NumPy
helpers below serve the analysis of saved chains.
"""
from dataclasses import dataclass

import numpy as np

from styne.backend import infer_backend
from styne.parameter.vector import Vector
from styne.statistics.interface import DensityInterface


class GaussianMixtureTarget(DensityInterface):
    """Finite Gaussian mixture on R^d, its gradient and its responsibilities.

    Evaluations accept one coordinate or a batch of them along leading axes.
    The density is normalised, which no sampler needs but which lets the
    surrogate family of the fidelity experiment share one convention.
    """

    def __init__(self, weights, centres, covariances):
        self.weights = np.asarray(weights, dtype=float)
        self.centres = np.atleast_2d(np.asarray(centres, dtype=float))
        self.covariances = np.asarray(covariances, dtype=float).reshape(
            self.centres.shape[0], self.centres.shape[1], self.centres.shape[1]
        )
        if self.weights.ndim != 1 or self.weights.size != self.centres.shape[0]:
            raise ValueError("One weight per component centre is required.")
        if np.any(self.weights < 0.0) or not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("Mixture weights must be non-negative and sum to one.")
        self.precisions = np.linalg.inv(self.covariances)
        signs, logDeterminants = np.linalg.slogdet(self.covariances)
        if np.any(signs <= 0.0):
            raise ValueError("Every component covariance must be s.p.d.")
        dimension = self.centres.shape[1]
        with np.errstate(divide="ignore"):
            logWeights = np.log(self.weights)
        self._offsets = (logWeights - 0.5 * logDeterminants
                         - 0.5 * dimension * np.log(2.0 * np.pi))

    @property
    def domainType(self):
        return Vector

    @property
    def domainDimension(self) -> int:
        return self.centres.shape[1]

    @property
    def components(self) -> int:
        return self.centres.shape[0]

    def mahalanobis(self, points):
        """Squared Mahalanobis distance of points to every component."""
        difference = np.asarray(points, dtype=float)[..., None, :] - self.centres
        return np.einsum(
            "...ki,kij,...kj->...k", difference, self.precisions, difference
        )

    def weighted_log_components(self, points):
        """log w_k + log phi_k at every point, components on the last axis."""
        return self._offsets - 0.5 * self.mahalanobis(points)

    def log_density(self, points):
        parts = self.weighted_log_components(points)
        largest = parts.max(axis=-1)
        # A component of weight zero contributes minus infinity, which the
        # largest finite part absorbs.
        return largest + np.log(np.exp(parts - largest[..., None]).sum(axis=-1))

    def responsibilities(self, points):
        """Probability r_k(v) that point v came from component k."""
        parts = self.weighted_log_components(points)
        return np.exp(parts - self.log_density(points)[..., None])

    def log_density_gradient(self, points):
        points = np.asarray(points, dtype=float)
        scaled = np.einsum(
            "kij,...kj->...ki", self.precisions, points[..., None, :] - self.centres
        )
        return -np.einsum("...k,...ki->...i", self.responsibilities(points), scaled)

    def _parts(self, coordinate):
        """log w_k + log phi_k and P_k (v - mu_k) on the backend of ``coordinate``."""
        backend = infer_backend(coordinate)
        metadata = backend.metadata(coordinate)

        def constant(array):
            return backend.asarray(array, dtype=metadata.dtype, device=metadata.device)

        difference = coordinate[..., None, :] - constant(self.centres)
        scaled = (constant(self.precisions) @ difference[..., :, None])[..., 0]
        quadratic = backend.namespace.sum(difference * scaled, axis=-1)
        return backend.namespace, constant(self._offsets) - 0.5 * quadratic, scaled

    def evaluate_log(self, parameter):
        namespace, parts, _ = self._parts(parameter.coordinate)
        return namespace.logsumexp(parts, axis=-1)

    def evaluate_log_gradient(self, parameter):
        namespace, parts, scaled = self._parts(parameter.coordinate)
        total = namespace.expand_dims(namespace.logsumexp(parts, axis=-1), axis=-1)
        weights = namespace.expand_dims(namespace.exp(parts - total), axis=-1)
        return -namespace.sum(weights * scaled, axis=-2)

    def neighbourhood_labels(self, points, radius=2.0):
        """Index of the component neighbourhood holding each point, else -1.

        The neighbourhood of component k is the ellipse whose semiaxes are
        ``radius`` component standard deviations along the principal axes,
        (v - mu_k)^T C_k^-1 (v - mu_k) <= radius^2.
        """
        distances = self.mahalanobis(points)
        nearest = np.argmin(distances, axis=-1)
        inside = np.take_along_axis(
            distances, nearest[..., None], axis=-1
        )[..., 0] <= radius ** 2
        return np.where(inside, nearest, -1)

    def largest_centre_distance(self) -> float:
        """D, the largest distance between two component centres."""
        difference = self.centres[:, None, :] - self.centres[None, :, :]
        return float(np.sqrt((difference ** 2).sum(axis=-1)).max())

    def largest_component_deviation(self) -> float:
        """s, the largest standard deviation along a covariance eigenvector."""
        return float(np.sqrt(np.linalg.eigvalsh(self.covariances).max()))

    def geometric_centre(self):
        """The average of the component centres, ignoring the weights."""
        return self.centres.mean(axis=0)

    def specification(self) -> dict:
        return {"weights": self.weights.tolist(), "centres": self.centres.tolist(),
                "covariances": self.covariances.tolist()}


@dataclass(frozen=True)
class NamedTarget:
    """A target with the name and source under which the experiments use it."""

    name: str
    density: GaussianMixtureTarget
    source: str


def bimodal(name):
    """The moderate and harder equally weighted bimodal targets on R."""
    separation, variance = {"moderate": (4.0, 0.4), "harder": (8.0, 0.2)}[name]
    centres = [[-0.5 * separation], [0.5 * separation]]
    return NamedTarget(name, GaussianMixtureTarget(
        [0.5, 0.5], centres, [[[variance]], [[variance]]]
    ), "DART preprint, multimodal traces")


def ring():
    """Eight equal components on a circle of radius 5, covariance 0.2025 I."""
    angles = 2.0 * np.pi * np.arange(1, 9) / 8.0
    centres = 5.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return NamedTarget("ring", GaussianMixtureTarget(
        np.full(8, 0.125), centres, np.repeat(0.2025 * np.eye(2)[None], 8, axis=0)
    ), "eight-mode ring of Berner et al., radius 5 and covariance 0.2025 I")


def published_four_component():
    """Appendix D.1 of He, Rojas and Tao (NeurIPS 2024), exactly as published."""
    covariances = [[[1.0, 0.5], [0.5, 1.0]], [[0.3, -0.2], [-0.2, 0.3]],
                   [[1.0, 0.3], [0.3, 1.0]], [[1.2, -1.0], [-1.0, 1.2]]]
    return NamedTarget("four-component", GaussianMixtureTarget(
        [0.1, 0.2, 0.3, 0.4],
        [[0.0, 0.0], [0.0, 11.0], [9.0, 9.0], [11.0, 0.0]], covariances,
    ), "he2024zeroth, Appendix D.1")


def trimodal():
    """The fixed target of the fidelity experiment."""
    return NamedTarget("trimodal", GaussianMixtureTarget(
        np.full(3, 1.0 / 3.0), [[-4.0, 0.0], [4.0, 0.0], [0.0, 5.0]],
        np.repeat(0.4 * np.eye(2)[None], 3, axis=0),
    ), "Chapter 4 fidelity experiment")


def fidelity_surrogate(fidelity):
    """Surrogate of fidelity a in [0, 1], equal to the trimodal target at a = 1.

    The third weight is a/3 and the other two share the rest. As a decreases,
    the first centre moves by (-2(1 - a), -1.5(1 - a)) and its covariance gains
    the off-diagonal entry 0.32(1 - a).
    """
    target = trimodal().density
    complement = 1.0 - fidelity
    weights = np.array([(1.0 - fidelity / 3.0) / 2.0,
                        (1.0 - fidelity / 3.0) / 2.0, fidelity / 3.0])
    centres = target.centres.copy()
    covariances = target.covariances.copy()
    centres[0] = [-4.0 - 2.0 * complement, -1.5 * complement]
    covariances[0] = 0.4 * np.array([[1.0, 0.8 * complement],
                                     [0.8 * complement, 1.0]])
    return GaussianMixtureTarget(weights, centres, covariances)


targets = {"moderate": lambda: bimodal("moderate"),
           "harder": lambda: bimodal("harder"), "ring": ring,
           "four-component": published_four_component, "trimodal": trimodal}



def isolated_fidelity(defect, fidelity):
    """One prescribed defect of the trimodal surrogate, without joint changes."""
    if defect not in ("weight", "shape", "shift") or not 0 <= fidelity <= 1:
        raise ValueError("A named defect and fidelity in [0, 1] are required.")
    exact = trimodal().density
    if fidelity == 1.0:
        return exact
    weights, centres, covariances = (exact.weights.copy(), exact.centres.copy(),
                                      exact.covariances.copy())
    complement = 1.0 - fidelity
    if defect == "weight":
        weights[:] = ((1.0 - fidelity / 3.0) / 2.0,
                      (1.0 - fidelity / 3.0) / 2.0, fidelity / 3.0)
    elif defect == "shape":
        covariances[1] = 0.4 * np.array([[1.0, 0.8 * complement],
                                         [0.8 * complement, 1.0]])
    else:
        centres[0] += complement * np.array([-2.0, -1.5])
    return GaussianMixtureTarget(weights, centres, covariances)


def ring_radius4():
    """Separate radius-4 target; preserve the historical radius-5 definition."""
    original = ring().density
    return NamedTarget("ring-radius4", GaussianMixtureTarget(
        original.weights, 0.8 * original.centres, original.covariances),
        "Author-approved radius-4 eight-mode ring, 30 October 2026")


def named(name) -> NamedTarget:
    return targets[name]()
