#!/usr/bin/env python3
"""Tests the check that Linux binaries load on Kapsl's floor (engine #574)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location(
    "check_linux_abi_ceiling", SCRIPT_DIR / "check-linux-abi-ceiling.py"
)
assert SPEC is not None and SPEC.loader is not None
ceiling = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ceiling
SPEC.loader.exec_module(ceiling)

# Cut from `readelf --version-info --wide` of the 0.3.3 llama.cpp CPU pack
# (linux-x86_64), the build that failed on Rocky Linux 9.
LLAMA_CPP_0_3_3 = """\
Version symbols section '.gnu.version' contains 3 entries:
 Addr: 0x0000000000002728  Offset: 0x002728  Link: 29 (.dynsym)
  000:   0 (*local*)       2 (GLIBC_2.2.5)   3 (GCC_3.0)

Version definition section '.gnu.version_d' contains 1 entry:
  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: libkapsl_backend_llama_cpp.so

Version needs section '.gnu.version_r' contains 6 entries:
 Addr: 0x0000000000002818  Offset: 0x002818  Link: 30 (.dynstr)
  000000: Version: 1  File: libgomp.so.1  Cnt: 3
  0x0060:   Name: OMP_1.0  Flags: none  Version: 30
  0x0070:   Name: GOMP_1.0  Flags: none  Version: 28
  0x0080:   Name: GOMP_4.0  Flags: none  Version: 31
  0x0010: Version: 1  File: libstdc++.so.6  Cnt: 4
  0x0090:   Name: GLIBCXX_3.4  Flags: none  Version: 15
  0x0140:   Name: GLIBCXX_3.4.29  Flags: none  Version: 20
  0x0150:   Name: GLIBCXX_3.4.30  Flags: none  Version: 38
  0x01d0:   Name: CXXABI_1.3.13  Flags: none  Version: 40
  0x0020: Version: 1  File: libgcc_s.so.1  Cnt: 1
  0x0200:   Name: GCC_4.2.0  Flags: none  Version: 50
  0x0040: Version: 1  File: libc.so.6  Cnt: 3
  0x0240:   Name: GLIBC_2.2.5  Flags: none  Version: 2
  0x0260:   Name: GLIBC_2.34  Flags: none  Version: 12
  0x0270:   Name: GLIBC_PRIVATE  Flags: none  Version: 13
"""


class VersionNeedsTests(unittest.TestCase):
    def test_reads_each_library_and_its_versions_from_the_needs_section_only(self):
        needs = ceiling.version_needs(LLAMA_CPP_0_3_3)
        self.assertIn(("libstdc++.so.6", "GLIBCXX_3.4.30"), needs)
        self.assertIn(("libgomp.so.1", "GOMP_4.0"), needs)
        self.assertIn(("libc.so.6", "GLIBC_PRIVATE"), needs)
        # The definition section names the file itself; it is not a need.
        self.assertNotIn("libkapsl_backend_llama_cpp.so", [version for _, version in needs])
        # libgomp 3, libstdc++ 4, libgcc_s 1, libc 3.
        self.assertEqual(len(needs), 11)

    def test_the_0_3_3_llama_cpp_pack_fails_on_glibcxx_3_4_30_only(self):
        found = ceiling.violations(ceiling.version_needs(LLAMA_CPP_0_3_3))
        self.assertEqual(
            found, [("libstdc++.so.6", "GLIBCXX_3.4.30", "the floor has GLIBCXX_3.4.29")]
        )

    def test_a_file_without_a_needs_section_needs_nothing(self):
        self.assertEqual(ceiling.version_needs("No version information found in this file.\n"), [])


class FloorTests(unittest.TestCase):
    def test_the_floor_itself_and_older_versions_pass(self):
        for version in (
            "GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17", "GLIBCXX_3.4.29", "GLIBCXX_3.4.9",
            "GLIBCXX_3.4", "CXXABI_1.3.13", "CXXABI_1.3",
        ):
            with self.subTest(version=version):
                self.assertIsNone(ceiling.above_floor(version))

    def test_newer_versions_fail(self):
        for version in ("GLIBC_2.35", "GLIBC_2.38", "GLIBCXX_3.4.30", "GLIBCXX_3.4.32",
                        "CXXABI_1.3.14", "CXXABI_1.4"):
            with self.subTest(version=version):
                self.assertIsNotNone(ceiling.above_floor(version))

    def test_versions_compare_as_numbers_not_text(self):
        # "2.4" < "2.34" as numbers, although "2.4" > "2.34" as text.
        self.assertIsNone(ceiling.above_floor("GLIBC_2.4"))
        self.assertIsNotNone(ceiling.above_floor("GLIBCXX_3.4.100"))

    def test_relr_relocations_need_glibc_2_36(self):
        self.assertEqual(ceiling.above_floor("GLIBC_ABI_DT_RELR"), "needs glibc 2.36")

    def test_other_libraries_and_unnumbered_versions_are_not_checked(self):
        for version in ("GLIBC_PRIVATE", "GOMP_5.1", "OMP_5.1", "GCC_12.0.0", "CXXABI_TM_1",
                        "CUDA_12.0", "libcudart.so.12"):
            with self.subTest(version=version):
                self.assertIsNone(ceiling.above_floor(version))


class ObjdumpTests(unittest.TestCase):
    def test_finds_the_symbol_with_the_version_bare_or_in_parentheses(self):
        older = (
            "0000000000000000      DF *UND*\t0000000000000000  GLIBCXX_3.4.30 "
            "std::condition_variable::wait(std::unique_lock<std::mutex>&)\n"
        )
        newer = (
            "0000000000000000      DF *UND*\t0000000000000000 (GLIBCXX_3.4.30) "
            "std::condition_variable::wait(std::unique_lock<std::mutex>&)\n"
        )
        for output in (older, newer):
            with self.subTest(output=output):
                self.assertEqual(
                    ceiling.symbols_in_objdump(output, "GLIBCXX_3.4.30"),
                    ["std::condition_variable::wait(std::unique_lock<std::mutex>&)"],
                )

    def test_a_shorter_version_does_not_match_a_longer_one(self):
        output = "0000000000000000      DF *UND*\t0000000000000000  GLIBCXX_3.4.30 symbol\n"
        self.assertEqual(ceiling.symbols_in_objdump(output, "GLIBCXX_3.4.3"), [])


class WheelTests(unittest.TestCase):
    def test_the_0_3_3_managed_wheels_install_on_the_floor(self):
        # From the SHA256SUMS of the 0.3.3 vLLM and SGLang packs; SGLang itself
        # is already at the floor.
        for name in (
            "sglang-0.5.23-cp312-cp312-manylinux_2_34_x86_64.whl",
            "torch-2.13.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl",
            "llguidance-1.9.1-cp39-abi3-manylinux_2_31_x86_64.whl",
            "nvidia_nvvm-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
            "charset_normalizer-3.5.3-cp312-cp312-manylinux1_x86_64."
            "manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl",
            "kapsl_vllm_connector-0.7.3-py3-none-any.whl",
        ):
            self.assertIsNone(ceiling.wheel_problem(name), name)

    def test_a_wheel_newer_than_the_floor_fails(self):
        self.assertEqual(
            ceiling.wheel_problem("sglang-0.6.0-cp312-cp312-manylinux_2_35_x86_64.whl"),
            "needs glibc 2.35; the floor has 2.34",
        )

    def test_the_oldest_of_a_wheels_tags_counts(self):
        name = "pkg-1.0-cp312-cp312-manylinux_2_17_x86_64.manylinux_2_39_x86_64.whl"
        self.assertIsNone(ceiling.wheel_problem(name))

    def test_versions_compare_as_numbers_not_text(self):
        self.assertIsNotNone(ceiling.wheel_problem("pkg-1.0-cp312-cp312-manylinux_2_100_x86_64.whl"))
        self.assertIsNone(ceiling.wheel_problem("pkg-1.0-cp312-cp312-manylinux_2_9_x86_64.whl"))

    def test_a_wheel_without_a_manylinux_tag_fails(self):
        for platform in ("linux_x86_64", "musllinux_1_2_x86_64"):
            problem = ceiling.wheel_problem(f"pkg-1.0-cp312-cp312-{platform}.whl")
            self.assertIn("has no manylinux tag", problem)

    def test_a_build_tag_is_read_and_other_files_are_refused(self):
        self.assertIsNone(ceiling.wheel_problem("pkg-1.0-1-cp312-cp312-manylinux2014_x86_64.whl"))
        self.assertEqual(ceiling.wheel_problem("pkg-1.0.tar.gz"), "is not named as a wheel")

    def test_wheels_mode_searches_directories_and_fails_on_one_bad_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "requirements.lock").write_text("pkg==1.0\n")
            (root / "good-1.0-py3-none-any.whl").write_bytes(b"")
            self.assertEqual(ceiling.main(["--wheels", str(root)]), 0)
            (root / "bad-1.0-cp312-cp312-manylinux_2_35_x86_64.whl").write_bytes(b"")
            self.assertEqual(ceiling.main(["--wheels", str(root)]), 1)


class FileTests(unittest.TestCase):
    def test_directories_are_searched_for_elf_files_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lib").mkdir()
            (root / "lib" / "libpack.so").write_bytes(ceiling.ELF_MAGIC + b"\x02\x01\x01")
            (root / "licenses").mkdir()
            (root / "licenses" / "LICENSE").write_text("text")
            (root / "backend-pack.json").write_text("{}")
            self.assertEqual(ceiling.elf_files([root]), [root / "lib" / "libpack.so"])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_a_symlink_is_checked_when_named_and_skipped_in_a_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "libpack.so.1"
            library.write_bytes(ceiling.ELF_MAGIC + b"\x02\x01\x01")
            link = root / "libpack.so"
            link.symlink_to(library.name)
            self.assertEqual(ceiling.elf_files([root]), [library])
            self.assertEqual(ceiling.elf_files([link]), [link])

    def test_a_missing_path_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(ceiling.main([str(Path(directory) / "missing")]), 2)

    def test_nothing_to_check_passes_without_readelf(self):
        # The packagers' tests hand in shell-script stand-ins for binaries.
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "kapsl"
            script.write_text("#!/bin/sh\necho fixture\n")
            original = ceiling.shutil.which
            ceiling.shutil.which = lambda name: None
            try:
                self.assertEqual(ceiling.main([str(script)]), 0)
            finally:
                ceiling.shutil.which = original


if __name__ == "__main__":
    unittest.main()
