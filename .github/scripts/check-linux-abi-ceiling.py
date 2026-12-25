#!/usr/bin/env python3
"""Refuse Linux binaries that need a newer C or C++ runtime than Kapsl's floor.

The floor is the oldest Linux the engine and its packs load on: Ubuntu 22.04
and the RHEL 9 family (Rocky, Alma), so glibc 2.34 and the libstdc++ of GCC
11. A file linked against a newer runtime loads on the build host and fails
on those hosts with "version `GLIBCXX_3.4.30' not found" (engine #574).

For every ELF file given (directories are searched), this reads what the file
needs from other libraries, as `readelf --version-info` prints it, and fails
when a GLIBC, GLIBCXX or CXXABI version is above the floor. Other versions
(libgomp's GOMP_*, libgcc_s's GCC_*) are not checked: a pack brings libgomp,
and libgcc_s of GCC 11 has every version GCC 11 code needs.

With --wheels the paths are Python wheels (directories are searched for
*.whl), which the managed packs install on the host when they start. pip there
takes a wheel only when one of its platform tags is `any` or a manylinux tag
no newer than the floor's glibc, so each wheel's tags are checked instead. A
wheel with no manylinux tag (`linux_x86_64`) fails: nothing says which glibc
it needs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

FLOOR = "Ubuntu 22.04 and the RHEL 9 family"
# The newest version of each runtime the floor provides.
CEILINGS: Dict[str, Tuple[int, ...]] = {
    "GLIBC": (2, 34),
    "GLIBCXX": (3, 4, 29),
    "CXXABI": (1, 3, 13),
}
# Version needs that are not a number but still require a newer glibc.
NEWER_THAN_FLOOR: Dict[str, str] = {
    # Added by `-z pack-relative-relocs`; only glibc 2.36 and later load it.
    "GLIBC_ABI_DT_RELR": "glibc 2.36",
}

# The glibc each legacy manylinux tag stands for (PEP 600).
LEGACY_MANYLINUX: Dict[str, Tuple[int, ...]] = {
    "manylinux1": (2, 5),
    "manylinux2010": (2, 12),
    "manylinux2014": (2, 17),
}
MANYLINUX_TAG = re.compile(r"manylinux_([0-9]+)_([0-9]+)_.+")

ELF_MAGIC = b"\x7fELF"
NEED_FILE = re.compile(r"\bFile:\s+(\S+)")
NEED_NAME = re.compile(r"\bName:\s+(\S+)")
NUMBERED = re.compile(r"([A-Z][A-Z_]*?)_([0-9]+(?:\.[0-9]+)*)")


def version_needs(readelf_output: str) -> List[Tuple[str, str]]:
    """The (library, version) pairs of a file's version needs section."""
    needs = []
    in_needs = False
    library = None
    for line in readelf_output.splitlines():
        if line.startswith("Version needs section"):
            in_needs = True
            continue
        if in_needs and line and not line[0].isspace():
            # The next section starts.
            in_needs = False
        if not in_needs:
            continue
        file_match = NEED_FILE.search(line)
        if file_match:
            library = file_match.group(1)
            continue
        name_match = NEED_NAME.search(line)
        if name_match and library is not None:
            needs.append((library, name_match.group(1)))
    return needs


def above_floor(version: str) -> Optional[str]:
    """Why `version` is above the floor, or None when the floor has it."""
    if version in NEWER_THAN_FLOOR:
        return f"needs {NEWER_THAN_FLOOR[version]}"
    match = NUMBERED.fullmatch(version)
    if not match:
        return None
    prefix, number = match.groups()
    ceiling = CEILINGS.get(prefix)
    if ceiling is None:
        return None
    if tuple(int(part) for part in number.split(".")) <= ceiling:
        return None
    return f"the floor has {prefix}_{'.'.join(str(part) for part in ceiling)}"


def violations(needs: Iterable[Tuple[str, str]]) -> List[Tuple[str, str, str]]:
    """Each need above the floor: (library, version, reason)."""
    found = []
    for library, version in needs:
        reason = above_floor(version)
        if reason is not None:
            found.append((library, version, reason))
    return found


def tag_glibc(tag: str) -> Optional[Tuple[int, ...]]:
    """The glibc a manylinux platform tag needs, or None for any other tag."""
    match = MANYLINUX_TAG.fullmatch(tag)
    if match:
        return int(match.group(1)), int(match.group(2))
    return LEGACY_MANYLINUX.get(tag.split("_", 1)[0])


def wheel_problem(filename: str) -> Optional[str]:
    """Why pip on the floor would refuse the wheel named `filename`, or None."""
    parts = filename[: -len(".whl")].split("-")
    # name-version(-build)-python-abi-platform; names and versions hold no "-".
    if not filename.endswith(".whl") or len(parts) not in (5, 6):
        return "is not named as a wheel"
    tags = parts[-1].split(".")
    if "any" in tags:
        return None
    needs = [need for need in (tag_glibc(tag) for tag in tags) if need is not None]
    if not needs:
        return f"has no manylinux tag ({parts[-1]}), so nothing says which glibc it needs"
    oldest = min(needs)
    ceiling = CEILINGS["GLIBC"]
    if oldest <= ceiling:
        return None
    return (f"needs glibc {'.'.join(str(part) for part in oldest)}; "
            f"the floor has {'.'.join(str(part) for part in ceiling)}")


def wheel_files(paths: Iterable[Path]) -> List[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(item for item in path.rglob("*.whl") if item.is_file()))
        else:
            files.append(path)
    return files


def check_wheels(wheels: List[Path]) -> int:
    failed = 0
    for wheel in wheels:
        problem = wheel_problem(wheel.name)
        if problem is not None:
            print(f"{wheel} {problem}.", file=sys.stderr)
            failed += 1
    count = f"{len(wheels)} {'wheel' if len(wheels) == 1 else 'wheels'}"
    if failed:
        print(f"{failed} of {count} would not install on {FLOOR}.", file=sys.stderr)
        return 1
    print(f"{count} {'installs' if len(wheels) == 1 else 'install'} on {FLOOR}.")
    return 0


def is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(4) == ELF_MAGIC
    except OSError:
        return False


def elf_files(paths: Iterable[Path]) -> List[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            # A symlink to a library in the same tree would be checked twice.
            candidates = sorted(item for item in path.rglob("*")
                                if item.is_file() and not item.is_symlink())
        else:
            candidates = [path]
        files.extend(item for item in candidates if is_elf(item))
    return files


def binaries(count: int) -> str:
    return f"{count} Linux {'binary' if count == 1 else 'binaries'}"


def symbols_needing(path: Path, version: str) -> List[str]:
    """The dynamic symbols of `path` bound to `version`, demangled when possible."""
    objdump = shutil.which("objdump")
    if objdump is None:
        return []
    result = subprocess.run([objdump, "-T", "-C", str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        return []
    return symbols_in_objdump(result.stdout, version)


def symbols_in_objdump(objdump_output: str, version: str) -> List[str]:
    """The symbol names `objdump -T` lists with `version`, shown bare or in
    parentheses depending on the binutils release."""
    pattern = re.compile(r"(?:^|\s)\(?" + re.escape(version) + r"\)?\s+(\S.*)$")
    symbols = set()
    for line in objdump_output.splitlines():
        match = pattern.search(line)
        if match:
            symbols.add(match.group(1).strip())
    return sorted(symbols)


def check(files: List[Path], readelf: str) -> int:
    failed = 0
    for path in files:
        result = subprocess.run(
            [readelf, "--version-info", "--wide", str(path)], capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"{path}: readelf failed: {result.stderr.strip()}", file=sys.stderr)
            failed += 1
            continue
        found = violations(version_needs(result.stdout))
        for library, version, reason in found:
            print(f"{path} needs {version} from {library}; {reason} ({FLOOR})", file=sys.stderr)
            for symbol in symbols_needing(path, version):
                print(f"  used by {symbol}", file=sys.stderr)
        if found:
            failed += 1
    if failed:
        print(f"{failed} of {binaries(len(files))} need a newer runtime than {FLOOR}.",
              file=sys.stderr)
        return 1
    print(f"{binaries(len(files))} {'loads' if len(files) == 1 else 'load'} on {FLOOR}.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="ELF files or directories to search")
    parser.add_argument("--wheels", action="store_true",
                        help="the paths are Python wheels or directories of them: check their tags")
    arguments = parser.parse_args(argv)
    missing = [path for path in arguments.paths if not path.exists()]
    if missing:
        for path in missing:
            print(f"{path} does not exist.", file=sys.stderr)
        return 2
    if arguments.wheels:
        wheels = wheel_files(arguments.paths)
        if not wheels:
            print("No wheels to check.")
            return 0
        return check_wheels(wheels)
    files = elf_files(arguments.paths)
    if not files:
        print("No Linux binaries to check.")
        return 0
    readelf = shutil.which("readelf")
    if readelf is None:
        print("readelf (binutils) is required to check Linux binaries.", file=sys.stderr)
        return 2
    return check(files, readelf)


if __name__ == "__main__":
    sys.exit(main())
