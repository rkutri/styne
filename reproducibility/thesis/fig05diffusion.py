"""Figures 5.5 and 5.6. Transient diffusion recovery and sampling efficiency."""
from dataclasses import dataclass
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np

from reproducibility.thesis.chapter5 import figures, transient
from reproducibility.thesis.fig05spatial import iat_per_location
from styne.mcmc import DARTFactory, MLDAFactory, PCNFactory, PreconditionedCrankNicolson
from styne.mcmc.diagnostics import DummyDiagnostics
from styne.parameter import Vector


@dataclass(frozen=True)
class Case:
    name: str
    method: str
    rootLength: int
    tempering: float
    code: int


cases = (
    Case("pcn", "pcn", 5, 1., 0),
    Case("mlda-L5", "mlda", 5, 1., 1),
    Case("tempered-mlda-L5", "mlda", 5, .5, 2),
    Case("dart-L5", "dart", 5, .5, 3),
    Case("dart-L120", "dart", 120, .5, 6),
    Case("dart-mixture-L120", "mixture", 120, .5, 0),
)
components = ((0., 1.), (.1, .9), (.5, .75), (2.5, .5))
coarse = (32, 1 / 1600)


class CountingPCN(PreconditionedCrankNicolson):
    """Expose the root acceptance count during NumPy scale tuning."""

    def step(self, state, rng):
        state, transition, rng = super().step(state, rng)
        self._counter[0] += int(transition.outcome)
        return state, transition, rng


class CountingPCNFactory(PCNFactory):
    def __init__(self, counter):
        super().__init__()
        self._counter = counter

    def _create_sampler(self):
        sampler = CountingPCN(self._target, self._beta, self._diagnostics,
                              self._acceptance, rng=self.rng)
        sampler._counter = self._counter
        return sampler


def sampler_for(problem, case, betas, counter=None):
    if case.method == "pcn":
        return PreconditionedCrankNicolson(problem.target, betas[0], DummyDiagnostics())
    root = CountingPCNFactory(counter) if counter is not None else PCNFactory()
    if case.method == "mlda":
        factory = MLDAFactory(root=root)
    else:
        factory = DARTFactory(root=root)
        factory.penaltyMetric = [.5]
        factory.approximation = [problem.gp.measure]
        factory.burnin = case.rootLength // 4
        factory.correctionType = "gaussian"
        if case.method == "mixture":
            factory.components = [
                {"penaltyMetric": gamma, "tempering": tau, "beta": beta,
                 "approximation": problem.gp.measure if gamma else None}
                for (gamma, tau), beta in zip(components, betas)]
            factory.weights = [.25] * len(components)
    factory.tempering = [case.tempering]
    factory.rootLength = [case.rootLength]
    factory.target = problem.target
    factory.surrogate = [problem.surrogate(coarse)]
    factory.root.beta = betas[0]
    factory.diagnostics = DummyDiagnostics()
    return factory.create()


def warmup(problem, case, start, rng, steps):
    # The historical Robbins-Monro rule uses the root acceptance for the
    # selected component. The release exposes outer-transition adaptation.
    logBetas = np.full(len(components) if case.method == "mixture" else 1, np.log(.1))
    position = start
    for index in range(steps):
        counter = [0]
        sampler = sampler_for(problem, case, np.exp(logBetas), counter)
        state, event, rng = sampler.step(sampler.initial_state(position), rng)
        position = state.parameter
        selected = int(event.component) if case.method == "mixture" else 0
        rate = float(event.outcome) if case.method == "pcn" else counter[0] / case.rootLength
        gain = (index + 1 + 100.) ** (-.6)
        logBetas[selected] = min(0., logBetas[selected] + gain * (rate - .3))
    return sampler_for(problem, case, np.exp(logBetas)), position, rng


def pilot_endpoint(problem, rep, budgets):
    # Both pilot stages consumed an initial standard-normal draw, including
    # the MLDA stage where the pCN endpoint then replaced that draw.
    pcn = Case("pilot pCN", "pcn", 8, .5, 7)
    mlda = Case("pilot MLDA", "mlda", 120, 1., 3)
    position = None
    for case, level, (burnin, samples) in zip((pcn, mlda), (16, 32), budgets):
        rng = np.random.default_rng([20261103, rep, case.code, level])
        priorDraw = Vector(rng.standard_normal(problem.gp.parameterDimension))
        start = priorDraw if position is None else position
        sampler, position, rng = warmup(problem, case, start, rng, burnin)
        state = sampler.initial_state(position)
        for index in range(samples):
            if index and index % 1000 == 0:
                state = sampler.initial_state(state.parameter)
            state, _, rng = sampler.step(state, rng)
        position = state.parameter
    return position


def draw_chain(problem, case, start, rep, burnin, samples, thinning, chunk):
    if case.method == "mixture":
        rng = np.random.default_rng([92160522, rep])
    else:
        rng = np.random.default_rng([20261120, rep, case.code])
        rng.standard_normal(problem.gp.parameterDimension)
    sampler, position, rng = warmup(problem, case, start, rng, burnin)
    readouts = np.empty((samples, len(problem.readoutGrid.to_array())))
    coordinates = np.empty((samples // thinning, problem.gp.parameterDimension))
    elapsed = 0.
    for first in range(0, samples, chunk):
        began = perf_counter()
        state = sampler.initial_state(position)
        sums = sampler.zero_sums(state)
        for i in range(first, min(first + chunk, samples)):
            state, event, rng = sampler.step(state, rng)
            sums = sampler.add_to_sums(sums, event)
            readouts[i] = problem.readout(state.parameter)
            if (i + 1) % thinning == 0:
                coordinates[(i + 1) // thinning - 1] = state.parameter.coordinate
        elapsed += perf_counter() - began
        position = state.parameter
    return readouts, coordinates, elapsed


def run(output, plt, requested, settings=transient.HeatSettings(), replications=7,
        burnin=5000, samples=200000, thinning=20, chunk=1000,
        pilotBudgets=((50000, 100000), (5000, 50000))):
    inputs = transient.generate_inputs(settings)
    problem = transient.Problem(settings, inputs)
    starts = [pilot_endpoint(problem, rep, pilotBudgets) for rep in range(min(replications, 3))]
    curves, rates = {}, {}
    recovery = "5.5" in requested
    efficiency = "5.6" in requested
    for case in cases:
        plotCurve = recovery and case.name != "dart-L120"
        if not plotCurve and not efficiency:
            continue
        atReadouts = case.name == "mlda-L5"
        grid = inputs["readoutPoints"] if atReadouts else inputs["display"]
        rows = samples if atReadouts else samples // thinning
        perTransition, perSecond = [], []
        # The original reports pooled actual draws. Map one method to disk
        # and take one location's empirical quantiles at a time.
        with TemporaryFile() as file:
            pool = (np.memmap(file, mode="w+", dtype="float64",
                              shape=(replications * rows, len(grid))) if plotCurve else None)
            try:
                for rep in range(replications):
                    print(case.name, rep + 1, flush=True)
                    readouts, coordinates, seconds = draw_chain(
                        problem, case, starts[rep % 3], rep, burnin, samples, thinning, chunk)
                    if efficiency:
                        ess = samples / iat_per_location(readouts)
                        perTransition.append(float(1000 * np.mean(ess) / samples))
                        perSecond.append(float(np.mean(ess) / seconds))
                    if plotCurve:
                        base = rep * rows
                        if atReadouts:
                            pool[base:base + rows] = readouts
                        else:
                            for first in range(0, rows, 1000):
                                batch = coordinates[first:first + 1000]
                                pool[base + first:base + first + len(batch)] = problem.permeability("display", batch)
                    del readouts, coordinates
                if plotCurve:
                    lower, upper = np.stack([np.quantile(pool[:, i], [.025, .975])
                                             for i in range(len(grid))], axis=1)
                    curves[case.name] = dict(position=grid, mean=np.mean(pool, axis=0),
                                             lower=lower, upper=upper)
            finally:
                del pool
        if efficiency:
            rates[case.name] = dict(perChainESSPer1000=perTransition, perChainESSPerSecond=perSecond)
    paths = []
    if recovery:
        data = dict(position=inputs["display"], truth=inputs["displayPermeability"],
                    measurement_locations=np.unique(inputs["sites"]), methods=curves)
        paths.extend(figures.diffusion_figure(data, output / "diffusion-coefficient-recovery", plt))
    if efficiency:
        paths.extend(figures.efficiency_figure(rates, output / "diffusion-efficiency", plt))
    return paths
