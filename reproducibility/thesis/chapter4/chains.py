"""The trajectory, random stream and mode-count conventions used in Chapter 4."""
from dataclasses import asdict, dataclass
import numpy as np
from reproducibility.thesis.chapter4 import design, runtime, samplers, targets
from styne.parameter.vector import Vector


@dataclass(frozen=True)
class ChainSpec:
    """One chain of a multimodal experiment.

    ``setting`` indexes the experiment's settings, the fidelity level in the
    fidelity experiment and zero elsewhere.
    """

    experiment: str
    target: str
    method: str
    replication: int
    seedRoot: int
    chains: int
    burnin: int
    samples: int
    checkpointInterval: int
    setting: int = 0
    fidelity: float = 1.0
    estimator: str = "gaussian"
    backend: str = "jax"

    def record(self) -> dict:
        return asdict(self)

    def seed_key(self):
        """The stream of the chain, shared by the estimator versions of Q3."""
        return (design.experimentCodes[self.experiment],
                design.targetCodes[self.target], design.methodCodes[self.method],
                self.setting, self.replication)

def build(spec: ChainSpec, setting: design.MultimodalSetting, backend):
    """Target, surrogate and styne sampler of ``spec``."""
    target = targets.named(spec.target).density
    surrogate = (target if spec.fidelity == 1.0
                 else targets.fidelity_surrogate(spec.fidelity))
    sampler = samplers.multimodal(spec.method, target, surrogate, setting,
                                  spec.estimator, backend)
    return target, surrogate, sampler

def chunk(sampler, backend, parameter, rng, transitions, runners):
    """States after every transition and the summed records of one chunk."""
    if backend.capabilities.transformedLoops:
        if transitions not in runners:
            runners[transitions] = sampler.compiled_trajectory(transitions)
        trajectory = runners[transitions](parameter, rng)
        return (trajectory.final, trajectory.rng, np.asarray(trajectory.coordinates),
                runtime.plain(trajectory.sums))
    state = sampler.initial_state(parameter)
    sums = sampler.zero_sums(state)
    states = np.empty((transitions, parameter.coordinate.shape[-1]))
    for index in range(transitions):
        state, transition, rng = sampler.step(state, rng)
        sums = sampler.add_to_sums(sums, transition)
        states[index] = state.parameter.coordinate
    return state.parameter, rng, states, runtime.plain(sums)

def mode_changes(labels, burnin):
    """Mode changes after burn-in and the modes visited after burn-in.

    A change is counted when the chain reaches a neighbourhood different from
    the last one it was in. States between neighbourhoods carry no label and
    do not count, and the last neighbourhood of the burn-in counts as the
    starting one.
    """
    last = -1
    for label in labels[:burnin]:
        if label >= 0:
            last = label
    changes = 0
    visited = set()
    for label in labels[burnin:]:
        if label < 0:
            continue
        visited.add(int(label))
        if last >= 0 and label != last:
            changes += 1
        last = label
    return changes, len(visited)


def trajectory(sampler, backend, initial, rng, burnin, samples, interval, runners=None):
    parameter = Vector(backend.asarray(np.asarray(initial, dtype=float)))
    runners = {} if runners is None else runners
    segments = []
    for phase in (burnin, samples):
        for start in range(0, phase, interval):
            parameter, rng, states, sums = chunk(
                sampler, backend, parameter, rng, min(interval, phase - start), runners)
            segments.append(states)
    return np.concatenate(segments)
