"""Original multi-chain sweep and running-mean summaries for Figure 4.9."""
from collections import defaultdict
import numpy as np
from reproducibility.thesis.chapter4 import design, logistic
from styne.utility.postprocessing import multichain_ess_per_iter


def logistic_summary(outputs):
    """ESS per transition and acceptance by cell, running-mean errors, reference."""
    setting = design.logisticDesign
    sweep = defaultdict(list)
    running = defaultdict(list)
    references = []
    for job, load in outputs:
        chain = job["chain"]
        if chain["task"] == "sweep":
            sweep[(chain["dimension"], chain["method"], chain["gammaIndex"])].append(load)
        elif chain["task"] == "running-mean":
            running[chain["method"]].append(load)
        else:
            references.append(load)
    rows = []
    for (dimension, method, gammaIndex), loaders in sorted(sweep.items()):
        members = [load() for load in loaders]
        projections = np.stack([np.asarray(member["projection"]) for member in members])
        acceptance = [member["accepted"]["samples"] / member["chain"]["samples"]
                      for member in members]
        rows.append({
            "dimension": dimension, "method": method, "gammaIndex": gammaIndex,
            "gammaOverL": (setting.gammaOverL[gammaIndex] if method == "dart"
                           else None),
            "chains": len(members),
            "essPerTransition": float(multichain_ess_per_iter(projections)),
            "acceptance": float(np.mean(acceptance)),
            "chainAcceptance": acceptance,
        })
    result = {"sweep": rows, "reference": None, "runningMean": None}
    reference = [load() for load in references]
    if reference:
        sums = np.stack([np.asarray(member["sums"]) for member in reference])
        counts = [member["chain"]["samples"] for member in reference]
        batches = np.stack([np.asarray(member["batchMeans"]) for member in reference])
        mean = sums.sum(axis=0) / np.sum(counts)
        chainMeans = sums / np.asarray(counts)[:, None]
        result["reference"] = {
            "chains": len(reference), "statesPerChain": counts,
            "mean": mean.tolist(), "chainMeans": chainMeans.tolist(),
            "batchMeanStandardError": (
                batches.reshape(-1, batches.shape[-1]).std(axis=0, ddof=1)
                / np.sqrt(batches.shape[0] * batches.shape[1])).tolist(),
            "acceptance": [member["accepted"]["samples"] / member["chain"]["samples"]
                           for member in reference],
        }
    if running and result["reference"] is not None:
        grid = logistic.running_mean_grid()
        target = np.asarray(result["reference"]["mean"])
        curves = {}
        for method, loaders in sorted(running.items()):
            errors = np.stack([
                np.abs(np.asarray(load()["gridMeans"]) - target).mean(axis=1)
                for load in loaders])
            curves[method] = {"chains": len(loaders),
                              "meanError": errors.mean(axis=0).tolist(),
                              "chainError": errors.tolist(),
                              "terminalError": errors[:, -1].tolist()}
        stored = min(len(curve["meanError"]) for curve in curves.values())
        result["runningMean"] = {"iterations": grid[:stored].tolist(),
                                 "methods": curves}
    return result
