"""Choose the device JAX runs on -- before anything imports JAX.

The simulator is *latency*-bound, not throughput-bound: one world of 8-32 agents
is a few thousand floats, and a step is dozens of tiny kernels (LiDAR ray-casts,
graph assembly, a one-layer GNN).  Measured on this box, DoubleIntegrator:

======================================  ==========  ==========
                                        JAX on CPU  JAX on GPU
======================================  ==========  ==========
training throughput (128 sub-envs)      5600 fps    1500 fps
eval step, GCBF+ policy, n=32           52 ms       94 ms
eval step, GCBF+ CBF-QP, n=32           428 ms      113 ms
eval step, SafetyPPO filter, n=32       36 ms       93 ms
======================================  ==========  ==========

So the default is ``cpu`` for the simulator and CUDA for PyTorch (PPO's updates
*are* throughput-bound and do belong on the GPU).  The exception is the CBF-QP
baseline at large team sizes, where the QP is big enough to pay for the GPU --
that is what ``--jax-platform gpu`` is for.  For wall-clock on a full sweep,
``--jobs`` (independent processes) beats either choice by roughly its own value.
"""
from __future__ import annotations

import os
import sys
import warnings

PLATFORMS = ("cpu", "gpu", "cuda", "auto")

#: ``JAX_PLATFORMS`` takes *backend* names.  "gpu" is not one of them any more:
#: with the plugin-based backends JAX walks the list itself and dies on rocm
#: ("module 'jaxlib.xla_extension' has no attribute 'GpuAllocatorConfig'")
#: before it ever reaches CUDA.
_BACKEND = {"gpu": "cuda"}


def select_jax_platform(platform: str) -> None:
    """Pin JAX to ``cpu`` / ``gpu``; ``auto`` leaves JAX's own choice alone.

    Must run before the first ``import jax`` -- JAX reads the backend once, so a
    late call would be silently ignored.  Child processes inherit the variable,
    which is how the parallel evaluation workers get the same platform.
    """
    if platform not in PLATFORMS:
        raise ValueError(f"jax platform must be one of {PLATFORMS}, got {platform!r}")
    if platform != "auto":
        backend = _BACKEND.get(platform, platform)
        if "jax" in sys.modules and os.environ.get("JAX_PLATFORMS") != backend:
            warnings.warn(
                "select_jax_platform() called after jax was imported; the "
                f"requested platform {platform!r} will not take effect.",
                RuntimeWarning, stacklevel=2)
        os.environ["JAX_PLATFORMS"] = backend
    # JAX would otherwise reserve 75% of the GPU on first use and leave nothing
    # for PyTorch, which shares the device.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
