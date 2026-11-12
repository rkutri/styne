"""Original backward-Euler heat equation, prior and observation generator."""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs

from styne.backend import get_backend, infer_backend
from styne.gp import GaussianProcess
from styne.gp.dna import DNAGPSpecification
from styne.gp.direct import DirectEvaluation
from styne.model.forwardmap import ForwardMap
from styne.model.representation.expansion import LinearExpansion
from styne.parameter import Vector
from styne.statistics import (
    Data, GaussianResponse, IIDCovarianceMatrix, MaternCovariance1D,
    RadonNikodym, RegressionLikelihood,
)
from styne.utility.finiteelement import p1_mass_lumped_1d, p1_stiffness_1d
from styne.utility.grid import Grid
from styne.utility.interpolation import Interpolation1D, linear_interpolation_matrix


@dataclass(frozen=True)
class Column:
    sites: int = 64
    generatingCells: int = 1024
    fineCells: int = 128
    resolution: int = 20
    lengthScale: float = .08
    smoothness: float = 1.5
    sigma: float = .5
    readoutPoints: int = 32
    displayPoints: int = 401
    noiseFraction: float = .01


@dataclass(frozen=True)
class HeatSettings:
    one: Column = field(default_factory=Column)
    fineTimeStep: float = 1 / 6400
    generatingTimeStep: float = 1 / 51200


class CubicDNAExpansion(LinearExpansion):
    """The same DNA native values, extended by styne's natural cubic spline."""

    def __init__(self, expansion):
        self._native = expansion
        basis = expansion.evaluate_native(np.eye(expansion.dimension)).T
        self._interpolant = Interpolation1D(expansion.nativeGrid.to_array().ravel(),
                                          basis, degree=3)

    @property
    def dimension(self):
        return self._native.dimension

    @property
    def resolution(self):
        return self._native.resolution

    @property
    def nativeGrid(self):
        return self._native.nativeGrid

    def _bind(self, grid):
        return DirectEvaluation(self._interpolant.evaluate(grid))

class CubicDNASpecification(DNAGPSpecification):
    def build(self, covariance):
        measure, expansion = super().build(covariance)
        return measure, CubicDNAExpansion(expansion)

    def rebuild(self, covariance, expansion):
        return self.build(covariance)

def log_conductivity_truth(points):
    """Preserve the left-hand oscillations and smoothly attenuate them on the right."""
    points = np.asarray(points, dtype=float)
    fraction = np.clip((points - .4) / .3, 0.0, 1.0)
    smooth = fraction ** 3 * (10.0 - 15.0 * fraction + 6.0 * fraction ** 2)
    envelope = 1.0 - .75 * smooth
    return .5 * np.sin(2.0 * np.pi * points) + .25 * envelope * np.sin(12.0 * np.pi * points)

class HeatForwardMap(ForwardMap):
    """Temperature at paired spatial sites and times, on a uniform P1 mesh."""

    def __init__(self, gp, cells, sites, times, timeStep):
        self._gp = gp
        self.cells = int(cells)
        self.vertices = np.linspace(0.0, 1.0, self.cells + 1)
        self.midpoints = (self.vertices[:-1] + self.vertices[1:]) / 2.0
        self._grid = Grid(self.midpoints[:, None])
        if gp is not None:
            gp.bind(self._grid)
        sites, self._siteIndices = np.unique(sites, return_inverse=True)
        self._times, self._timeIndices = np.unique(times, return_inverse=True)
        self.timeStep = float(timeStep)
        self._steps = np.rint(self._times / self.timeStep).astype(int)
        if not np.allclose(self._steps * self.timeStep, self._times, rtol=0, atol=1e-12):
            raise ValueError("Observation times must lie on the time grid.")
        self._read = linear_interpolation_matrix(sites, self.vertices)[:, 1:-1]
        self._initial = np.sin(np.pi * self.vertices[1:-1])
        self._inverseMass = 1.0 / p1_mass_lumped_1d(self.vertices).diagonal()[1]

    @property
    def pType(self):
        return Vector

    @property
    def pDim(self):
        return self._gp.parameterDimension

    def evaluate_log_conductivity(self, logConductivity):
        stiffness = p1_stiffness_1d(self.vertices, np.exp(np.asarray(logConductivity)))
        scale = self.timeStep * self._inverseMass
        diagonal = 1.0 + scale * stiffness.diagonal()[1:-1]
        offDiagonal = scale * stiffness.diagonal(1)[1:-1]
        diagonal, offDiagonal, info = dpttrf(diagonal, offDiagonal,
                                           overwrite_d=1, overwrite_e=1)
        if info:
            raise RuntimeError(f"Backward-Euler factorisation failed: {info}")
        temperature = self._initial[:, None].copy()
        observations = np.empty((self._read.shape[0], len(self._times)))
        previous = 0
        for column, stop in enumerate(self._steps):
            for _ in range(previous, stop):
                temperature, info = dpttrs(diagonal, offDiagonal, temperature, overwrite_b=1)
            observations[:, column] = self._read @ temperature[:, 0]
            previous = stop
        return observations[self._siteIndices, self._timeIndices]

    def _prepare(self, parameter):
        return self._gp.evaluate(parameter.coordinate, self._grid)

    def _evaluate(self, preparedState):
        return self.evaluate_log_conductivity(preparedState)

def generate_inputs(configuration, seed=20261101):
    """Analytic spatial truth evaluated on a separately refined generating mesh."""
    one = configuration.one
    sites = np.arange(1, one.sites + 1) / (one.sites + 1.0)
    times = np.array([0.02, 0.06, 0.15])
    pairedSites = np.tile(sites, len(times))
    pairedTimes = np.repeat(times, len(sites))
    generating = HeatForwardMap(None, one.generatingCells, pairedSites, pairedTimes,
                                configuration.generatingTimeStep)
    noiseless = generating.evaluate_log_conductivity(log_conductivity_truth(generating.midpoints))
    noiseSD = one.noiseFraction  # Relative to the unit initial-temperature maximum.
    noise = noiseSD * np.random.default_rng(seed).standard_normal(len(noiseless))
    readout = (np.arange(one.readoutPoints) + 0.5) / one.readoutPoints
    display = np.linspace(0.0, 1.0, one.displayPoints)
    return {"sites": pairedSites, "times": pairedTimes,
            "observations": noiseless + noise, "noiselessObservations": noiseless,
            "noise": noise, "noiseSD": np.array(noiseSD),
            "readoutPoints": readout, "readoutPermeability": np.exp(log_conductivity_truth(readout)),
            "display": display, "displayPermeability": np.exp(log_conductivity_truth(display))}


class Problem:
    """GP, observations, fine target and coarse likelihoods on one backend."""

    def __init__(self, settings, inputs):
        self.settings = settings
        self.times = np.asarray(inputs["times"])
        self.backend = get_backend("numpy")
        geometry = settings.one
        covariance = MaternCovariance1D(geometry.lengthScale, geometry.smoothness, geometry.sigma ** 2)
        self.gp = GaussianProcess(covariance, CubicDNASpecification(geometry.resolution, 1))
        self.sites = np.asarray(inputs["sites"])
        count = len(np.asarray(inputs["observations"]))
        self.noiseSD = float(inputs["noiseSD"])
        self.data = Data(dimension=count, design=self.sites)
        self.data.measurement = np.asarray(inputs["observations"], dtype=float)
        self.response = GaussianResponse(IIDCovarianceMatrix(
            count, self.backend.asarray(float(inputs["noiseSD"]) ** 2,
                                        dtype=np.float64)))
        self.fineMesh = geometry.fineCells
        self.fineMap = self.forward_map(self.fineMesh)
        self.likelihood = RegressionLikelihood(self.data, self.fineMap, self.response)
        self.target = RadonNikodym(self.gp.measure, self.likelihood)
        self.coarseMaps = {}
        self.readoutGrid = Grid(np.asarray(inputs["readoutPoints"]).reshape(
            len(inputs["readoutPoints"]), -1))
        self.gp.bind(self.readoutGrid)
        self.displays = {name: Grid(np.asarray(inputs[name]).reshape(
            len(inputs[name]), -1)) for name in ("display", "section") if name in inputs}
        for grid in self.displays.values():
            self.gp.bind(grid)

    def forward_map(self, mesh):
        cells, step = mesh if isinstance(mesh, tuple) else (mesh, self.settings.fineTimeStep)
        return HeatForwardMap(self.gp, cells, self.sites, self.times, step)

    def coarse_likelihood(self, level):
        if level not in self.coarseMaps:
            self.coarseMaps[level] = self.forward_map(level)
        return RegressionLikelihood(self.data, self.coarseMaps[level], self.response)

    def surrogate(self, level):
        return RadonNikodym(self.gp.measure, self.coarse_likelihood(level))

    def start(self):
        return Vector(self.backend.zeros(self.gp.parameterDimension, dtype=np.float64))

    def readout(self, parameter):
        """Permeability at the fixed read-out points."""
        namespace = infer_backend(parameter.coordinate).namespace
        return namespace.exp(self.gp.evaluate(parameter.coordinate, self.readoutGrid))

    def permeability(self, name, coordinates):
        """Permeability on a display grid for saved coordinates, one row each."""
        return np.exp(np.asarray(self.gp.evaluate(
            self.backend.asarray(np.asarray(coordinates), dtype=np.float64),
            self.displays[name])))
