"""gsplat JIT settings for tools/gfm. Import this module before anything imports gsplat.

The lifter renders 32-channel class vectors, which the repo's shared build (NUM_CHANNELS="3,4",
``instant_nurec.predict.render_preview._configure_gsplat_build``) does not compile. This module builds into its own
extension directory, ``.cache/torch_extensions_gfm``, with NUM_CHANNELS="3,4,17,32", so the shared cache that the
training and preview runs load is never rebuilt. Toolchain: the env's own compilers, as ``tools/viewer.py`` sets them.
"""

from __future__ import annotations

import os
import sys

from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
NUM_CHANNELS = "3,4,17,32"


def configure() -> None:
    prefix = sys.prefix
    os.environ["TORCH_EXTENSIONS_DIR"] = str(REPO / ".cache" / "torch_extensions_gfm")
    os.environ["NUM_CHANNELS"] = NUM_CHANNELS
    os.environ.setdefault("BUILD_3DGUT", "1")
    os.environ.setdefault("CUDA_HOME", prefix)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    bin_dir = os.path.join(prefix, "bin")
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    cc, cxx = (os.path.join(prefix, "bin", f"x86_64-conda-linux-gnu-{name}") for name in ("cc", "c++"))
    if "CXX" not in os.environ and os.path.exists(cxx):
        os.environ.setdefault("CC", cc)
        os.environ["CXX"] = cxx
        if "-ccbin" not in os.environ.get("NVCC_PREPEND_FLAGS", ""):
            os.environ["NVCC_PREPEND_FLAGS"] = f"{os.environ.get('NVCC_PREPEND_FLAGS', '')} -ccbin={cxx}"


configure()
