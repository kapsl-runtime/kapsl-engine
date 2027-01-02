#!/usr/bin/env python3
"""Compile Triton's launcher into a pack, so its host needs no C compiler.

  add-triton-launcher.py TRITON_WHEEL

Run with the Python of the pack, which gets the launcher: the file depends on
the Python version. TRITON_WHEEL is the Triton the pack installs.

Triton compiles the launcher itself here, as it would on the host. It links it
to the NVIDIA driver's libcuda.so.1, which a build host does not have, so a
library with the same name and the functions the launcher calls stands in. At
the end Triton starts once more, now without a compiler.

kapsl_triton_launcher.py, next to this script, is what gives Triton the
launcher on the host.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

MODULE = "kapsl_triton_launcher"
START_TRITON = "from triton.backends.nvidia.driver import CudaUtils; CudaUtils()"


def stand_in_driver(nvidia: Path, work: Path) -> Path:
    """A folder with a libcuda.so.1 that has the functions driver.c calls."""
    launcher = work / "launcher.o"
    subprocess.run(
        ["gcc", "-c", "-fPIC", str(nvidia / "driver.c"), "-o", str(launcher),
         f"-I{nvidia / 'include'}", f"-I{sysconfig.get_paths()['include']}"],
        check=True,
    )
    undefined = subprocess.run(
        ["nm", "--undefined-only", "--format=posix", str(launcher)],
        check=True, capture_output=True, text=True,
    ).stdout
    names = [line.split()[0] for line in undefined.splitlines()]
    functions = [name for name in names if name.startswith("cu")]
    if not functions:
        raise SystemExit("Triton's launcher calls no CUDA function: has driver.c changed?")
    source = work / "libcuda.c"
    source.write_text("".join(f"void {name}(void) {{}}\n" for name in functions))
    driver = work / "driver"
    driver.mkdir()
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", str(source),
         "-o", str(driver / "libcuda.so.1")],
        check=True,
    )
    return driver


def start_triton(triton: Path, driver: Path, cache: Path, **environment: str) -> None:
    """Start Triton's CUDA backend in this Python, as the first kernel does."""
    inherited = {name: value for name, value in os.environ.items()
                 if name != "CC" and not name.startswith("TRITON_")}
    subprocess.run(
        [sys.executable, "-B", "-c", START_TRITON],
        check=True,
        env={
            **inherited,
            "PYTHONPATH": str(triton),
            "TRITON_CACHE_DIR": str(cache),
            "TRITON_LIBCUDA_PATH": str(driver),
            "LD_LIBRARY_PATH": str(driver),
            # Every function of the launcher has to be found at once.
            "LD_BIND_NOW": "1",
            **environment,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheel", type=Path, metavar="TRITON_WHEEL")
    wheel = parser.parse_args().wheel

    site_packages = Path(sysconfig.get_paths()["platlib"])
    package = site_packages / MODULE
    with tempfile.TemporaryDirectory(prefix="triton-launcher.") as scratch:
        work = Path(scratch)
        triton = work / "triton-wheel"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(triton)
        driver = stand_in_driver(triton / "triton" / "backends" / "nvidia", work)

        compiled = work / "compiled"
        start_triton(triton, driver, compiled, CC="gcc")
        launchers = list(compiled.glob("*/cuda_utils.*"))
        licenses = [path for path in triton.glob("triton-*.dist-info/**/LICENSE*") if path.is_file()]
        if len(launchers) != 1 or not licenses:
            raise SystemExit(f"{wheel.name}: launchers {launchers}, licenses {licenses}")

        package.mkdir()
        shutil.copyfile(Path(__file__).with_name(f"{MODULE}.py"), package / "__init__.py")
        shutil.copyfile(launchers[0], package / launchers[0].name)
        shutil.copyfile(licenses[0], package / "LICENSE-triton")
        (site_packages / f"{MODULE}.pth").write_text(
            f'import os; os.environ.setdefault("TRITON_CACHE_MANAGER", "{MODULE}:LauncherCache")\n'
        )

        # As on a host with the driver only. Triton fails here if it has to
        # compile anything.
        start_triton(triton, driver, work / "empty", PATH="")
    print(f"Added {launchers[0].name} of {wheel.name}")


if __name__ == "__main__":
    main()
