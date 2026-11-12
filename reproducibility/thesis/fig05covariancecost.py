"""Figure 5.3. Serial, fresh-process measurements with the published laptop workload."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from reproducibility.thesis.chapter5.memory import RSSMonitor

threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def worker(cell, folder):
    with RSSMonitor() as allmem:
        import jax
        jax.config.update("jax_enable_x64", True)
        from reproducibility.thesis.chapter5 import dnacost
        cfg = json.loads((folder / "configuration.json").read_text())
        cost = SimpleNamespace(**cfg["dnaCost"])
        hierarchy = SimpleNamespace(**cfg["dnaHierarchy"])
        afterimports=allmem.memory_info().rss
        with np.load(folder/'inputs.npz',allow_pickle=False) as z:
            sites=z[cell['scenario']+'-sites'][:cell['observations']].copy()
            counts=z[cell['scenario']+'-counts'][:cell['observations']].copy()
        baseline=allmem.memory_info().rss
        start=time.perf_counter()
        with RSSMonitor() as setupmem:
            operation,dimension,backend,_=dnacost.candidate_operation(
                cell['representation'],cell['scenario'],sites,counts,hierarchy,cost,cell['q'],20261002)
            states=dnacost.candidates(cost,hierarchy,cell['scenario'])
            values=[backend.asarray(np.array(v),dtype=np.float64) for v in states]
            setupseconds=time.perf_counter()-start
            start=time.perf_counter()
            result=operation(values[0]); result.block_until_ready()
            firstseconds=time.perf_counter()-start
            assert np.isfinite(float(np.asarray(result)))
        with RSSMonitor() as warmmem:
            for value in values:
                result=operation(value); result.block_until_ready()
                assert np.isfinite(float(np.asarray(result)))
        timings=[]
        with RSSMonitor() as updatemem:
            for passindex in range(3):
                for candidate,value in enumerate(values):
                    start=time.perf_counter(); result=operation(value); result.block_until_ready()
                    seconds=time.perf_counter()-start
                    likelihood=float(np.asarray(result))
                    if not np.isfinite(likelihood) or not np.isfinite(seconds) or seconds<=0:
                        raise ValueError('Nonfinite likelihood or nonpositive timing')
                    timings.append({'pass':passindex,'candidate':candidate,'seconds':seconds,'logLikelihood':likelihood})

    times = np.asarray([t["seconds"] for t in timings])
    return dict(**cell, medianSeconds=float(np.median(times)),
                lowerQuartileSeconds=float(np.quantile(times, .25)),
                upperQuartileSeconds=float(np.quantile(times, .75)),
                processPeakBytes=allmem.peakBytes)


def run(output, plt, sizes=None):
    from dataclasses import asdict
    from reproducibility.thesis.chapter5 import dnacost, figures, spatial_data, tail

    cost = dnacost.DNACostSettings()
    sizes = cost.observations if sizes is None else sizes
    hierarchy = SimpleNamespace(truthResolution=500, dataSeed=42, displayResolution=100,
                                scenarios=cost.scenarios, variance=.75, intercept=.5)
    inputs, _ = spatial_data.generate_inputs(hierarchy, max(sizes))
    env = {**os.environ, **{key: "1" for key in threads}, "JAX_PLATFORMS": "cpu"}
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        (folder / "configuration.json").write_text(json.dumps(
            {"dnaCost": asdict(cost), "dnaHierarchy": vars(hierarchy)}))
        np.savez(folder / "inputs.npz", **{k: v for k, v in inputs.items()
                                          if k.endswith(("-counts", "-sites"))})
        for n in sizes:
            for scenario in cost.scenarios:
                cutoff = tail.tail_audit(spatial_data.defaultScenarios[scenario].smoothness, n,
                                         hierarchy.intercept, dnacost.candidates(cost, hierarchy, scenario),
                                         cost.epsilon, cost.threshold, cost.maxResolution)["correctedResolution"]
                for rep in cost.representations:
                    if rep == "cholesky" and n >= 8192:
                        continue
                    cell = dict(observations=n, scenario=scenario, representation=rep,
                                q=cutoff if rep == "dna" else None)
                    print(scenario, rep, n, cell["q"], flush=True)
                    result = subprocess.check_output(
                        [sys.executable, "-m", "reproducibility.thesis.fig05covariancecost",
                         str(folder), json.dumps(cell)], cwd=Path(__file__).resolve().parents[2], env=env)
                    rows.append(json.loads(result))
    arrays = {}
    for scenario in cost.scenarios:
        for rep in cost.representations:
            group = [r for r in rows if r["scenario"] == scenario and r["representation"] == rep]
            for key in ("observations", "medianSeconds", "lowerQuartileSeconds", "upperQuartileSeconds", "processPeakBytes"):
                arrays[f"{scenario}-{rep}-{key}"] = np.asarray([row[key] for row in group])
    return figures.dna_cost_figure(arrays, {}, output / "dna-cost", plt)


if __name__ == "__main__":
    print(json.dumps(worker(json.loads(sys.argv[2]), Path(sys.argv[1]))))
