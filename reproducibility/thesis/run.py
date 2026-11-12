"""Regenerate the selected dissertation figures with the published settings."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import sys


root = Path(__file__).resolve().parents[2]
scripts = {
    "4.2": "fig04ratio", "4.3": "fig04bimodal",
    "4.4": "fig04multimodal", "4.5": "fig04multimodal",
    "4.6": "fig04multimodal", "4.7": "fig04multimodal",
    "4.8": "fig04multimodal", "4.9": "fig04logistic",
    "5.2": "fig05spatial", "5.3": "fig05covariancecost",
    "5.4": "fig05hierarchy", "5.5": "fig05diffusion", "5.6": "fig05diffusion",
}


def use_one_cpu():
    # Apply before importing numerical libraries. Child benchmark workers
    # inherit the numerical thread settings and process affinity.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    elif os.name == "nt":
        import ctypes
        from ctypes import wintypes
        process = wintypes.HANDLE(-1)
        mask, available = ctypes.c_size_t(), ctypes.c_size_t()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(available)):
            raise ctypes.WinError(ctypes.get_last_error())
        core = ctypes.c_size_t(mask.value & -mask.value)
        if not kernel.SetProcessAffinityMask(process, core):
            raise ctypes.WinError(ctypes.get_last_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", metavar="FIGURE", choices=scripts, nargs="+",
                        help="figure numbers: " + ", ".join(scripts))
    parser.add_argument("--output", type=Path, default=root / "reproducibility" / "figures" / "thesis",
                        help="directory for vector PDFs and PNG previews")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    use_one_cpu()
    sys.path.insert(0, str(root))
    from reproducibility.thesis.chapter4 import style
    plt, renderer = style.activate()
    if renderer != "lualatex-libertinus":
        parser.exit(1, "Install LuaLaTeX and the Libertinus text and math fonts for the thesis figures.\n")
    chosen = list(dict.fromkeys(args.figures))
    diffusion = [f for f in chosen if scripts[f] == "fig05diffusion"]
    for number in chosen:
        module = import_module("reproducibility.thesis." + scripts[number])
        if scripts[number] == "fig05diffusion":
            if number != diffusion[0]:
                continue
            paths = module.run(args.output, plt, diffusion)
        elif scripts[number] == "fig04multimodal":
            paths = module.run(args.output, plt, number)
        else:
            paths = module.run(args.output, plt)
        print(*paths, sep="\n", flush=True)


if __name__ == "__main__":
    main()
