"""Figure 4.9. Logistic regression with the original sweep, reference and prior starts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from reproducibility import support
from reproducibility.thesis.chapter4 import design, figures, logistic
from reproducibility.thesis.chapter4.logistic_summary import logistic_summary

seed = 4710520261
extension_seed = 4710520272
mala_steps = {2: .38, 4: .35, 8: .30, 16: .26, 32: .26}


def experiment():
    setting = design.logisticDesign
    for dimension in setting.dimensions:
        for method in ("dart", "dart-mixture", "mala"):
            parameters = ([gamma * setting.smoothness for gamma in setting.gammaOverL]
                          if method == "dart" else [mala_steps[dimension] if method == "mala" else 0.0])
            for index, parameter in enumerate(parameters):
                for rep in range(setting.chains):
                    yield logistic.LogisticChain("sweep", dimension, method, rep, parameter,
                                                 index if method == "dart" else -1,
                                                 setting.sweepBurnin, setting.samples(dimension), seed)
    dimension = setting.runningMeanDimension
    for rep in range(setting.chains):
        yield logistic.LogisticChain("reference", dimension, "mala", rep, mala_steps[dimension],
                                     -1, setting.referenceBurnin, setting.referenceSamples, seed)
    for method, parameter in (("dart", setting.runningMeanGammaOverL * setting.smoothness),
                              ("dart-mixture", 0.0), ("mala", mala_steps[dimension]),
                              ("mlda", 2.4), ("mrw", .16)):
        for rep in range(2 * setting.chains):
            yield logistic.LogisticChain("running-mean", dimension, method, rep, parameter, -1,
                                         0, setting.runningMeanTransitions,
                                         seed if rep < setting.chains else extension_seed)


def run(output, plt):
    with TemporaryDirectory() as folder:
        outputs = []
        for index, chain in enumerate(experiment()):
            print(chain.task, chain.dimension, chain.method, chain.replication, flush=True)
            path = Path(folder) / str(index)
            signature = chain.record()
            logistic.run(chain, path, signature)
            def load(path=path, signature=signature):
                return support.load_checkpoint(path / "chain.npz", signature)
            outputs.append(({"chain": signature}, load))
        summary = logistic_summary(outputs)
    return figures.logistic_figure(summary, output / "logistic-figure-production", plt)
