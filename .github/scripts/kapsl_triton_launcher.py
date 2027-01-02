"""Triton's launcher, compiled when this pack was built.

The first time a process runs a Triton kernel, Triton compiles one C file, its
launcher, with the C compiler of the host and keeps the result in its cache. A
host with only the NVIDIA driver has no C compiler (engine #655). This cache
hands Triton the launcher that lies next to this file, and is Triton's own
cache for everything else. A launcher that does not load is compiled by Triton
as usual.

add-triton-launcher.py installs this module in a pack's Python, and a .pth file
that names the class in TRITON_CACHE_MANAGER, Triton's setting for it.
"""

import os

from triton.runtime.cache import FileCacheManager


class LauncherCache(FileCacheManager):
    def get_file(self, filename):
        if filename.startswith("cuda_utils."):
            packed = os.path.join(os.path.dirname(__file__), filename)
            if os.path.exists(packed):
                return packed
        return super().get_file(filename)
