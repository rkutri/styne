"""The numerical design of the Chapter 4 experiments.

Every setting is a decision of the author, a rule stated with its reason, or
the outcome of a declared bounded qualification. The rules take geometry as
their only input, so they never see a reporting chain. Reporting and
qualification draw from separate seed roots. The setting decisions are in the
dissertation records `experiments/protocols/chapter4-production-decisions-
20261005.md` and the preparation report beside them.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np

from reproducibility.thesis.chapter4 import targets

# Entropy roots of every random stream. A stream is identified by its root
# and an experiment-specific key, so no two experiments share draws.
reportingSeed = 4_710_520_261
qualificationSeed = 4_710_520_262

experimentCodes = {
    "ratio": 1, "bimodal": 2, "ring": 3, "four-component": 4, "fidelity": 5,
    "logistic-sweep": 6, "logistic-running-mean": 7, "logistic-reference": 8,
    "Q1": 11, "Q2": 12, "Q3": 13, "logistic-tuning": 14, "rehearsal": 15,
    "QR": 16, "ratio-calibration": 17, "compatibility": 18, "QMRW": 19,
}

# Entropy roots of the final run of 13 October 2026. Its new ratio roots and
# the extension replications draw from the first, its calibration and
# root-length qualification from the second, so neither shares a stream with
# the evidence of the earlier roots above.
finalReportingSeed = 4_710_520_263
finalQualificationSeed = 4_710_520_264
mrwQualificationSeed = 4_710_520_265
mrwReportingSeed = 4_710_520_266
mixtureQualificationSeed = 4_710_520_267
mixtureReportingSeed = 4_710_520_268
localQualificationSeed = 4_710_520_269
localReportingSeed = 4_710_520_270
localisationQualificationSeed = 4_710_520_271
localisationReportingSeed = 4_710_520_274
localisationRepairQualificationSeed = 4_710_520_275
localisationLongQualificationSeed = 4_710_520_276

targetCodes = {"moderate": 1, "harder": 2, "ring": 3, "four-component": 4,
               "trimodal": 5}
multimodalMethods = ("mrw", "mala", "dart", "dart-mixture", "dart-multilevel")
fidelityMethods = ("dart", "dart-mixture", "dart-multilevel")
methodLabels = {"mrw": "MRW", "mala": "MALA", "dart": "DART",
                "dart-mixture": "DART (mixture)",
                "dart-multilevel": "DART (multilevel)", "mlda": "MLDA",
                "dart-hessian": "DART (Hessian)"}
methodCodes = {method: index for index, method in enumerate(
    ("mrw", "mala", "dart", "dart-mixture", "dart-multilevel", "mlda",
     "dart-hessian"), start=1)}

fidelities = (1.0, 0.75, 0.5, 0.25, 0.1, 0.025, 0.01, 0.0025, 0.0)


def stream(root, *key):
    """The NumPy generator of the stream ``key`` under the entropy ``root``."""
    return np.random.default_rng([int(root), *(int(part) for part in key)])


def round_significant(value, digits=2):
    """``value`` rounded to ``digits`` significant figures."""
    if value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    return round(value, digits - 1 - exponent)


@dataclass(frozen=True)
class ChainBudget:
    """Outer transitions of every chain and the chains of every cell."""

    chains: int
    burnin: int
    samples: int
    checkpointInterval: int


# Author decisions: eight chains of 24,000 samples after 2,000 burn-in
# transitions in one dimension, 50 chains of 50,000 samples in two. The
# 15,000 burn-in transitions discard 23 percent of each two-dimensional run.
bimodalBudget = ChainBudget(chains=8, burnin=2_000, samples=24_000,
                            checkpointInterval=2_000)
planarBudget = ChainBudget(chains=50, burnin=15_000, samples=50_000,
                           checkpointInterval=5_000)

# Author decision: every chain starts in the geometric middle, the barrier at
# zero in one dimension and the average of the component centres in two.
starts = {"moderate": (0.0,), "harder": (0.0,), "ring": (0.0, 0.0),
          "four-component": (5.0, 5.0), "trimodal": (0.0, 5.0 / 3.0)}

tempering = 0.5
rootLength = 20
multilevelTempering = (0.25, 0.5)
multilevelRootLengths = (20, 10)
mixtureScales = 5
neighbourhoodRadius = 2.0
displayedStates = 5_000
traceStates = 800
representativeChain = 0


@dataclass(frozen=True)
class MultimodalSetting:
    """Method parameters of one multimodal target, with the rules' inputs."""

    target: str
    largestCentreDistance: float
    largestDeviation: float
    dimension: int
    gamma: float
    beta: float
    mixtureWidths: tuple
    mixtureGammas: tuple
    mixtureBetas: tuple
    multilevelBeta: float
    multilevelBurnin: tuple
    mrwStep: float
    malaStep: float
    mixtureTemperings: tuple = None
    multilevelGammas: tuple = None
    mrwCalibrationIdentity: str = None
    rootCalibrationIdentity: str = None

    def record(self) -> dict:
        return asdict(self)


def root_beta(gamma, rootNoise):
    """pCN step of a root preconditioned against gamma I with noise scale h.

    The penalty reference N(x, I/gamma) makes the pCN noise beta/sqrt(gamma),
    so beta = sqrt(gamma) h keeps it at h, capped to keep beta below one.
    """
    return min(0.9, math.sqrt(gamma) * rootNoise)


def multimodal_setting(name, malaStep, rootBetas=None, mrwStep=None):
    """The geometric rules applied to the target ``name``.

    D is the largest distance between centres and s the largest component
    standard deviation. DART localises at 1/D^2, so its local law spans the
    whole target. The mixture widths run geometrically from 10 D, almost no
    localisation, to 1.5 s, slightly wider than a mode. The root noise scale
    D/(2 sqrt(d)) lets a weakly localised root cross the target in a few
    steps. The MRW step is supplied by separate within-mode acceptance tuning.
    """
    density = targets.named(name).density
    distance = density.largest_centre_distance()
    deviation = density.largest_component_deviation()
    dimension = density.domainDimension
    rootNoise = distance / (2.0 * math.sqrt(dimension))
    gamma = 1.0 / distance ** 2
    widths = tuple(float(width) for width in np.geomspace(
        10.0 * distance, 1.5 * deviation, mixtureScales))
    gammas = tuple(1.0 / width ** 2 for width in widths)
    initialBetas = {
        "single": root_beta(gamma, rootNoise),
        "mixture": tuple(root_beta(value, rootNoise) for value in gammas),
        "multilevel": root_beta(gamma, rootNoise),
    }
    rootBetas = initialBetas if rootBetas is None else rootBetas
    return MultimodalSetting(
        target=name, largestCentreDistance=distance,
        largestDeviation=deviation, dimension=dimension, gamma=gamma,
        beta=float(rootBetas["single"]), mixtureWidths=widths,
        mixtureGammas=gammas,
        mixtureBetas=tuple(rootBetas["mixture"]),
        multilevelBeta=float(rootBetas["multilevel"]),
        multilevelBurnin=tuple(length // 4 for length in multilevelRootLengths),
        mrwStep=mrwStep,
        malaStep=malaStep,
    )


# Q1 tunes MALA on these components. Each case lists the target and the
# indices of its components with that covariance.
malaCases = {
    "moderate": ("moderate", (0,)), "harder": ("harder", (0,)),
    "ring": ("ring", (0,)), "four-component-1": ("four-component", (0,)),
    "four-component-2": ("four-component", (1,)),
    "four-component-3": ("four-component", (2,)),
    "four-component-4": ("four-component", (3,)),
}

# QR tunes the actual pCN reporting roots on these eight distinct component
# covariances. The final trimodal steps are fixed along the fidelity axis.
rootCases = {
    "moderate": ("moderate", 0), "harder": ("harder", 0),
    "ring": ("ring", 0), "four-component-1": ("four-component", 0),
    "four-component-2": ("four-component", 1),
    "four-component-3": ("four-component", 2),
    "four-component-4": ("four-component", 3),
    "trimodal": ("trimodal", 0),
}
rootAcceptanceGoal = 0.3
rootAcceptanceTolerance = 0.05
maximumRootProbes = 14
malaAcceptanceGoal = 0.55
malaTolerance = 0.05
tuningTransitions = 1_000
maximumBisections = 12


@dataclass(frozen=True)
class RatioDesign:
    """The Gaussian ratio experiment of the final run, decided on 13 October 2026.

    The surrogate potential is g(v) = v^T C^-1 v/2 with tau = 1/2, for the
    Matern covariance of smoothness 1/2 and length scale 0.03 on equally
    spaced sites in [0, 1]. The marginal variance 1/2 offsets the tempering.
    Every point uses 1,000 independent roots. The upper panel discards an
    explicit 3,000 root states and estimates from the next 6,000 non-terminal
    states, so its roots have length 9,000 and their terminal state is the
    proposal. The lower panel keeps one burn-in state per four estimation
    states. 'lowerSamples' is the starting grid of the root-length
    qualification, which may extend it before the final freeze.

    The pCN step of every point is calibrated separately, towards root
    acceptance 'calibrationGoal' within 'calibrationTolerance', by a bounded
    search between 'calibrationBounds' with independent qualification
    streams. A probe runs as many roots of the point's own length from x = 0
    as 'calibrationProbeStates' root steps require, at least one.
    """

    lengthScale: float = 0.03
    smoothness: float = 0.5
    marginalVariance: float = 0.5
    tempering: float = 0.5
    currentState: str = "Gaussian surrogate mean (zero)"
    upperDimension: int = 16
    upperGammas: tuple = (0.01, 0.023714, 0.056234, 0.133352, 0.316228,
                          0.749894, 1.778279, 4.216965, 10.0)
    upperBurnin: int = 3_000
    upperSamples: int = 6_000
    lowerDimensions: tuple = (2, 16, 64)
    lowerGamma: float = 0.1
    lowerSamples: tuple = (20, 100, 500, 2_000, 10_000, 25_000, 50_000)
    lowerBurninDivisor: int = 4
    roots: int = 1_000
    rootsPerJob: int = 50
    calibrationGoal: float = 0.3
    calibrationTolerance: float = 0.05
    calibrationBounds: tuple = (1e-4, 1.0)
    calibrationMaximumProbes: int = 14
    calibrationProbeStates: int = 4_000

    def burnin(self, slice, samples) -> int:
        """Leading non-terminal root states discarded before estimation."""
        if slice == "upper":
            if samples != self.upperSamples:
                raise ValueError("The upper panel has one estimation count.")
            return self.upperBurnin
        return samples // self.lowerBurninDivisor

    def points(self, lowerSamples=None):
        """Every data point as (slice, dimension, gamma, burn-in, samples)."""
        lowerSamples = self.lowerSamples if lowerSamples is None else lowerSamples
        rows = [("upper", self.upperDimension, gamma,
                 self.upperBurnin, self.upperSamples) for gamma in self.upperGammas]
        rows += [("lower", dimension, self.lowerGamma,
                  self.burnin("lower", samples), samples)
                 for dimension in self.lowerDimensions for samples in lowerSamples]
        return rows


ratioDesign = RatioDesign()

# The previous ratio design, kept as the record of the evidence it produced
# on 6 October 2026. Its covariance-trace step rule is withdrawn.
previousRatioDesign = {
    "upperSamples": 50_000, "upperBurninRule": "samples // 4",
    "lowerDimensions": (2, 16, 64, 128), "lowerGamma": 0.5, "roots": 200,
    "beta": "min(0.9, 2 sqrt(gamma/tr((2C)^-1)))",
}


@dataclass(frozen=True)
class LogisticDesign:
    """The logistic regression experiment, unchanged apart from fresh seeds.

    The data seed keeps the posterior of the existing experiment. The mixture
    keeps its four scales, gamma_ref (0.01, 0.1, 1, 10) with
    gamma_ref = d/tr(B^-1), under the stated scope assumption. Root samplers
    aim at acceptance 0.3 without gradients and 0.5 with them, the author's
    rule of 6 October, so the MRW root of MLDA aims at 0.3.
    """

    dataSeed: int = 2027
    observations: int = 240
    physicalAlpha: float = 3.0
    priorPrecision: float = 1.0
    tempering: float = 0.5
    dimensions: tuple = (2, 4, 8, 16, 32)
    gammaOverL: tuple = (0.01, 0.023714, 0.056234, 0.133352, 0.2, 0.316228,
                         0.749894, 1.778279, 4.216965, 10.0)
    mixtureMultipliers: tuple = (0.01, 0.1, 1.0, 10.0)
    chains: int = 8
    sweepBurnin: int = 25_000
    sweepSamples: tuple = (100_000, 100_000, 100_000, 100_000, 800_000)
    runningMeanDimension: int = 16
    runningMeanTransitions: int = 200_000
    runningMeanGammaOverL: float = 0.2
    runningMeanGrid: int = 350
    referenceBurnin: int = 25_000
    referenceSamples: int = 4_800_000
    referenceBatch: int = 10_000
    mldaRootLength: int = 10
    malaAcceptanceGoal: float = 0.55
    mrwAcceptanceGoal: float = 0.25
    mldaRootAcceptanceGoal: float = 0.3
    checkpointInterval: int = 25_000

    @property
    def smoothness(self) -> float:
        """L = 1 + n/(4 alpha), the upper curvature bound in coordinates."""
        return self.priorPrecision + self.observations / (4.0 * self.physicalAlpha)

    def samples(self, dimension) -> int:
        return self.sweepSamples[self.dimensions.index(dimension)]


logisticDesign = LogisticDesign()
