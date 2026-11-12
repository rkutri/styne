"""The computing backend of the Chapter 4 chains and their random keys.

Reporting chains run styne's compiled trajectories on its JAX backend, in
double precision on one CPU thread. A chain's key is formed from the same
entropy as its NumPy stream, two 32-bit words of its seed sequence, and its
data are stored in checkpoints.
"""
import os

import numpy as np

singleThread = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


def jax_backend():
    """styne's JAX backend, configured before its first computation."""
    os.environ.setdefault("XLA_FLAGS", singleThread)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    from styne.backend import get_backend
    return get_backend("jax")


def numpy_backend():
    from styne.backend import get_backend
    return get_backend("numpy")


def backend_named(name):
    return jax_backend() if name == "jax" else numpy_backend()


def random_state(backend, root, *key):
    """The random state of the stream ``key`` under the entropy ``root``."""
    entropy = [int(root), *(int(part) for part in key)]
    if backend.name == "numpy":
        return np.random.default_rng(entropy)
    import jax
    words = np.random.SeedSequence(entropy).generate_state(2, dtype=np.uint32)
    return jax.random.wrap_key_data(words)


def stored_state(rng):
    """``rng`` as plain data for a checkpoint."""
    if isinstance(rng, np.random.Generator):
        return {"numpy": rng.bit_generator.state}
    import jax
    return {"jax": np.asarray(jax.random.key_data(rng))}


def restored_state(stored):
    if "numpy" in stored:
        rng = np.random.default_rng()
        rng.bit_generator.state = stored["numpy"]
        return rng
    import jax
    return jax.random.wrap_key_data(np.asarray(stored["jax"], dtype=np.uint32))


def plain(sums):
    """Running sums of transition records as NumPy values."""
    if isinstance(sums, dict):
        return {name: plain(value) for name, value in sums.items()}
    return np.asarray(sums)
