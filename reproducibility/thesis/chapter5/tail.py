"""DNA cutoff selection for the laptop covariance-update experiment."""
from functools import lru_cache
import math
import time
import numpy as np

from styne.gp.dna import DNAGPSpecification
from styne.gp.dnautility import BoundaryCondition, BC
from styne.statistics import MaternCovariance2D, PoissonResponse


def tail_variances(weights, q: int, d: int):
    """All isotropic-cutoff tails by accumulating each spectral shell once.

    A mode belongs to shell max(mu), so reverse shell sums give exactly the
    modes outside each square cutoff without constructing q partitions.
    """
    if d not in (1, 2) or q < 1:
        raise ValueError("Expected a positive resolution and dimension one or two.")
    weights = np.asarray(weights)
    conditions = BoundaryCondition.all_combinations(d)
    dimension = sum(bc.block_size(q) for bc in conditions)
    if weights.shape != (dimension,):
        raise ValueError(f"Expected {dimension} spectral weights.")
    shells = np.zeros(q + 1)
    offset = 0
    for bc in conditions:
        size = bc.block_size(q)
        axes = [np.arange(0 if bc[index] == BC.NEUMANN else 1, q + 1)
                for index in range(d)]
        shell = axes[0] if d == 1 else np.maximum(axes[0][:, None], axes[1])
        shells += np.bincount(
            shell.ravel(), weights=weights[offset:offset + size] ** 2,
            minlength=q + 1,
        )
        offset += size
    return 2.0 ** -d * np.cumsum(shells[:0:-1])[::-1]


unitRoundoff = float(np.finfo(float).eps) / 2.0
evaluationRoundoff = 64.0 * unitRoundoff
# phi(r) = sigma^2 P(kappa r) exp(-kappa r) with P's coefficients, for the
# closed-form Matern covariances of the campaign's smoothnesses.
maternProfiles = {1.5: (1.0, 1.0), 2.5: (1.0, 1.0, 1.0 / 3.0)}


def matern_profile(smoothness):
    for value, coefficients in maternProfiles.items():
        if np.isclose(float(smoothness), value):
            return coefficients
    raise ValueError("The tail audit uses the closed-form Matern covariances of "
                     "smoothness 3/2 and 5/2.")


@lru_cache(maxsize=512)
def spectral_quantities(smoothness, length, sigma, maxResolution, alpha=1.0):
    """The truncated DNA zero-lag variance, the partial tails and their cost.

    These are the finite spectral sums the resolution rule already forms:
    2^-d sum w^2 over the modes up to 'maxResolution', summed exactly
    rounded, and the variance beyond each cutoff below it. The seconds are
    the preparation cost of resolution selection for this covariance state.
    """
    began = time.perf_counter()
    covariance = MaternCovariance2D(length, smoothness, sigma ** 2)
    weights = np.asarray(DNAGPSpecification(maxResolution, 2, alpha)
                         .build(covariance)[1].spectralWeights, dtype=float)
    tails = tail_variances(weights, maxResolution, 2)
    truncated = 0.25 * math.fsum((weights ** 2).tolist())
    return tails, truncated, time.perf_counter() - began


def exponential_moment_tail(power, rate, start):
    """The integral of x^power exp(-rate x) over [start, infinity)."""
    return math.exp(-rate * start) * math.fsum(
        math.factorial(power) / math.factorial(index) * start ** index
        / rate ** (power - index + 1) for index in range(power + 1))


def image_residual_bound(profile, rate, variance, dimension, radius):
    """A bound on the images of sup norm beyond ``radius``.

    There are (2m+1)^d - (2m-1)^d images of sup norm m, each at distance at
    least 2 alpha m, where phi is at most its value at 2 alpha m because phi
    decreases. The envelope Q(x) exp(-rate x) decreases beyond deg(Q)/rate,
    so the sum over m > radius is at most its integral from ``radius``.
    """
    counts = {1: (2.0,), 2: (0.0, 8.0)}[dimension]
    scaled = [coefficient * rate ** power for power, coefficient in enumerate(profile)]
    envelope = np.convolve(counts, scaled)
    if radius < (len(envelope) - 1) / rate:
        raise ValueError("The image envelope still increases at this radius.")
    return variance * math.fsum(coefficient * exponential_moment_tail(power, rate, radius)
                                for power, coefficient in enumerate(envelope))


def image_correction(smoothness, length, sigma, alpha=1.0, dimension=2,
                     maximumRadius=64):
    """The periodisation correction sum over eta != 0 of phi(2 alpha eta).

    By the image identity of Chapter 3 the untruncated DNA covariance is the
    periodisation of phi with period 2 alpha, so its zero-lag variance is the
    marginal variance plus this sum. Images up to sup norm 'radius' are
    evaluated by the closed-form covariance at their Euclidean distances, the
    rest is bounded, and the radius doubles until that bound is below the
    unit roundoff of the marginal variance.
    """
    from styne.statistics.stationary import matern_covariance, matern_kappa
    profile = matern_profile(smoothness)
    variance = float(sigma) ** 2
    rate = 2.0 * float(alpha) * float(matern_kappa(float(length), float(smoothness)))
    degree = (dimension - 1) + (len(profile) - 1)
    radius = max(1, math.ceil(degree / rate))
    while True:
        residual = image_residual_bound(profile, rate, variance, dimension, radius)
        if residual <= unitRoundoff * variance or radius >= maximumRadius:
            break
        radius = min(2 * radius, maximumRadius)
    axis = np.arange(-radius, radius + 1, dtype=float)
    grids = np.meshgrid(*([axis] * dimension), indexing="ij")
    norms = np.sqrt(sum(grid ** 2 for grid in grids)).ravel()
    distances = 2.0 * float(alpha) * norms[norms > 0.0]
    values = np.asarray(matern_covariance(distances, float(length), float(smoothness),
                                          variance), dtype=float)
    correction = math.fsum(values.tolist())
    return {"correction": correction, "radius": int(radius),
            "images": int(distances.size), "residualBound": residual,
            "evaluationError": (evaluationRoundoff + unitRoundoff) * correction}


def assess_tail(tails, truncated, truncatedError, tailsError, marginal, correction,
                correctionError, residual, observations, fisher, epsilon, threshold,
                toleranceFraction):
    """The remainder beyond the largest resolution and the cutoffs it gives.

    The infinite DNA zero-lag variance is the marginal variance plus the
    periodisation correction. The remainder is that less the truncated
    variance, with bounds from every evaluation, summation and subtraction
    error and the image residual. A remainder whose upper bound is negative
    is unexplained cancellation and makes the state inconsistent, with no
    corrected cutoff. One whose lower bound alone is negative lies within
    the error, and the remainder, a sum of positive spectral terms, is then
    taken between zero and the upper bound. The corrected cutoffs add the
    remainder to the partial tails at both bounds, and they are ambiguous
    when the bounds select different cutoffs. The variance tolerance is
    'toleranceFraction' of the variance whose information is the smaller
    threshold.
    """
    tails = np.asarray(tails, dtype=float)
    scale = float(observations) * float(fisher)
    reference = marginal + correction
    remainder = reference - truncated
    subtraction = unitRoundoff * max(abs(reference), abs(truncated))
    lower = remainder - (correctionError + truncatedError + subtraction)
    upper = remainder + (correctionError + residual + truncatedError + subtraction)
    tolerance = toleranceFraction * min(epsilon, threshold) / scale
    if upper < 0.0:
        cancellation = "unexplained-negative"
    elif lower < 0.0:
        cancellation = "within-error"
    else:
        cancellation = "resolved"
    implemented = scale * tails
    negligible = correction + correctionError + residual <= tolerance
    row = {"marginalVariance": marginal, "periodisationCorrection": correction,
           "correctionNegligible": bool(negligible),
           "reference": "analytic marginal variance" if negligible
           else "marginal variance and periodisation images",
           "truncatedVariance": truncated, "remainder": remainder,
           "relativeRemainder": remainder / marginal,
           "remainderBounds": [lower, upper], "cancellation": cancellation,
           "varianceTolerance": tolerance,
           "toleranceMet": bool((upper - lower) / 2.0 <= tolerance),
           "fisherWeight": float(fisher), "remainderInformation": scale * remainder,
           "resolution": first_below(implemented, epsilon),
           "coarseResolution": first_below(implemented, threshold)}
    if cancellation == "unexplained-negative":
        row.update(admissibleBounds=None, correctedResolution=None,
                   correctedResolutionLower=None, correctedCoarseResolution=None,
                   correctedCoarseResolutionLower=None, ambiguous=None)
        return row
    low = max(lower, 0.0)
    high = scale * (tails + tailsError + upper)
    optimistic = scale * (tails - tailsError + low)
    row.update(admissibleBounds=[low, upper],
               correctedResolution=first_below(high, epsilon),
               correctedResolutionLower=first_below(optimistic, epsilon),
               correctedCoarseResolution=first_below(high, threshold),
               correctedCoarseResolutionLower=first_below(optimistic, threshold))
    row["ambiguous"] = bool(
        row["correctedResolution"] != row["correctedResolutionLower"]
        or row["correctedCoarseResolution"] != row["correctedCoarseResolutionLower"])
    return row


def largest(rows, key):
    """The largest cutoff over the states, None when one state has none."""
    values = [row[key] for row in rows]
    return None if any(value is None for value in values) else max(values)


def tail_audit(smoothness, observations, intercept, states, epsilon=0.1,
               threshold=1.0, maxResolution=1024, checkResolution=6, alpha=1.0,
               toleranceFraction=1e-3):
    """The resolution rule against the prior variance it omits.

    For every declared covariance state the implemented rule fixes q from
    the partial tails 2^-d sum w^2 of the modes between q and
    'maxResolution'. The audit adds the variance beyond 'maxResolution',
    the infinite DNA zero-lag variance less the truncated one, and reports
    the corrected cutoffs, their ambiguity and the tolerance met. The check
    at 'checkResolution' confirms on the native grid that the code's
    zero-lag variance is 2^-d sum w^2 at every point. The audit checks
    omitted prior variance only. The Fisher-information rule stays the
    approximation the thesis describes, not a posterior-error guarantee.
    """
    rows = []
    for length, sigma in states:
        length, sigma = float(length), float(sigma)
        hits = spectral_quantities.cache_info().hits
        tails, truncated, preparation = spectral_quantities(
            float(smoothness), length, sigma, int(maxResolution), float(alpha))
        reused = spectral_quantities.cache_info().hits > hits
        began = time.perf_counter()
        images = image_correction(smoothness, length, sigma, alpha)
        fisher = np.exp(intercept + 0.5 * sigma ** 2)
        truncatedError = (evaluationRoundoff + unitRoundoff) * truncated
        tailsError = (evaluationRoundoff + (9 * int(maxResolution) + 4)
                      * unitRoundoff) * truncated
        row = assess_tail(tails, truncated, truncatedError, tailsError, sigma ** 2,
                          images["correction"], images["evaluationError"],
                          images["residualBound"], observations, fisher, epsilon,
                          threshold, toleranceFraction)
        rows.append({"lengthScale": length, "standardDeviation": sigma, **row,
                     "imageRadius": images["radius"], "images": images["images"],
                     "imageResidualBound": images["residualBound"],
                     "correctionEvaluationError": images["evaluationError"],
                     "truncatedVarianceError": truncatedError, "tailsError": tailsError,
                     "preparationSeconds": 0.0 if reused else preparation,
                     "preparationReused": reused,
                     "auditSeconds": time.perf_counter() - began})
    result = {
        "smoothness": smoothness, "observations": observations,
        "maxResolution": maxResolution, "epsilon": epsilon, "threshold": threshold,
        "alpha": alpha, "toleranceFraction": toleranceFraction, "states": rows,
        "selectedResolution": largest(rows, "resolution"),
        "selectedCoarseResolution": largest(rows, "coarseResolution"),
        "inconsistent": any(row["cancellation"] == "unexplained-negative"
                            for row in rows),
        "toleranceMet": all(row["toleranceMet"] for row in rows),
        "correctionNegligible": all(row["correctionNegligible"] for row in rows),
        "preparationSeconds": sum(row["preparationSeconds"] for row in rows),
        "auditSeconds": sum(row["auditSeconds"] for row in rows),
        "zeroLag": zero_lag_check(smoothness, states[0], checkResolution, alpha)}
    for name in ("Resolution", "CoarseResolution"):
        if result["inconsistent"]:
            result[f"corrected{name}"] = result[f"corrected{name}Lower"] = None
            continue
        result[f"corrected{name}"] = largest(rows, f"corrected{name}")
        result[f"corrected{name}Lower"] = largest(rows, f"corrected{name}Lower")
    result["ambiguous"] = not result["inconsistent"] and (
        any(row["ambiguous"] for row in rows)
        or result["correctedResolution"] != result["correctedResolutionLower"]
        or result["correctedCoarseResolution"]
        != result["correctedCoarseResolutionLower"])
    result["changed"] = not result["inconsistent"] and (
        result["correctedResolution"] != result["selectedResolution"]
        or result["correctedCoarseResolution"] != result["selectedCoarseResolution"])
    return result


def first_below(information, bound):
    """The smallest resolution whose tail information is at most ``bound``."""
    below = np.flatnonzero(information <= bound)
    return int(below[0]) if below.size else None


def zero_lag_check(smoothness, state, resolution, alpha=1.0):
    """The pointwise variance of a small expansion against 2^-d sum w^2.

    Every basis function is evaluated on the native grid, boundary points
    included, so the identity is checked at each point, not on average.
    """
    length, sigma = state
    covariance = MaternCovariance2D(float(length), float(smoothness), float(sigma) ** 2)
    _, expansion = DNAGPSpecification(resolution, 2, float(alpha)).build(covariance)
    basis = np.asarray(expansion.evaluate_native(np.eye(expansion.dimension)))
    pointwise = np.sum(basis ** 2, axis=0)
    formula = 0.25 * float(np.sum(np.asarray(expansion.spectralWeights) ** 2))
    deviation = float(np.max(np.abs(pointwise - formula)) / formula)
    return {"resolution": resolution, "points": int(pointwise.size),
            "formula": formula, "maximumRelativeDeviation": deviation,
            "pointwiseExact": deviation < 1e-10}
