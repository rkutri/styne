"""Figure 4.3. The ten published chain traces, beginning after burn-in."""
from reproducibility.thesis.chapter4 import chains, design, figures, runtime

settings = {'moderate': {'beta': 0.3,
              'dimension': 1,
              'gamma': 0.006858710562414266,
              'largestCentreDistance': 4.0,
              'largestDeviation': 0.6324555320336759,
              'malaStep': 1.2,
              'mixtureBetas': [0.044, 0.088, 0.23, 0.65],
              'mixtureGammas': [6.858710562414266e-05,
                                0.0006858710562414267,
                                0.006858710562414266,
                                0.06858710562414266],
              'mixtureTemperings': [0.25, 0.5, 0.75, 1.0],
              'mixtureWidths': [120.74767078498864,
                                38.18376618407356,
                                12.074767078498864,
                                3.8183766184073566],
              'mrwStep': 2.7,
              'multilevelBeta': 0.42,
              'multilevelBurnin': [5, 2],
              'multilevelGammas': [0.006858710562414266, 0.006858710562414266],
              'target': 'moderate'},
 'harder': {'beta': 0.3,
            'dimension': 1,
            'gamma': 0.013850415512465374,
            'largestCentreDistance': 8.0,
            'largestDeviation': 0.4472135954999579,
            'malaStep': 0.88,
            'mixtureBetas': [0.044, 0.088, 0.23, 0.71],
            'mixtureGammas': [0.00013850415512465375,
                              0.0013850415512465374,
                              0.013850415512465374,
                              0.13850415512465375],
            'mixtureTemperings': [0.25, 0.5, 0.75, 1.0],
            'mixtureWidths': [84.970583144992,
                              26.870057685088806,
                              8.497058314499201,
                              2.6870057685088806],
            'mrwStep': 1.9,
            'multilevelBeta': 0.42,
            'multilevelBurnin': [5, 2],
            'multilevelGammas': [0.013850415512465374, 0.013850415512465374],
            'target': 'harder'}}
seeds = {('harder', 'dart'): 4710520274,
 ('harder', 'dart-mixture'): 4710520274,
 ('harder', 'dart-multilevel'): 4710520274,
 ('harder', 'mala'): 4710520261,
 ('harder', 'mrw'): 4710520266,
 ('moderate', 'dart'): 4710520274,
 ('moderate', 'dart-mixture'): 4710520274,
 ('moderate', 'dart-multilevel'): 4710520274,
 ('moderate', 'mala'): 4710520261,
 ('moderate', 'mrw'): 4710520266}


def run(output, plt):
    backend = runtime.jax_backend()
    tuned = {name: design.MultimodalSetting(**values) for name, values in settings.items()}
    traces = {}
    for (name, method), seed in seeds.items():
        spec = chains.ChainSpec("bimodal", name, method, 0, seed, 1, 2000, 24000, 2000)
        _, _, sampler = chains.build(spec, tuned[name], backend)
        rng = runtime.random_state(backend, spec.seedRoot, *spec.seed_key())
        states = chains.trajectory(sampler, backend, design.starts[name], rng,
                                   spec.burnin, spec.samples, spec.checkpointInterval)
        traces[f"{name}|1|{method}"] = {"trace": states[spec.burnin:spec.burnin + design.traceStates, 0]}
    return figures.bimodal({"representative": traces}, tuned, output / "bimodal-nomenclature", plt)
