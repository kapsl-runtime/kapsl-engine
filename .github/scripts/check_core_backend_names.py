#!/usr/bin/env python3
"""Fail when kapsl-engine-core names a serving backend in its code.

The engine core treats every backend alike. What it has to know about one
comes from that backend's signed pack manifest, so a comparison with a
backend's name, or a constant for one backend, does not belong there.

Tests, their fixtures and comments may name backends.
"""

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kapsl-runtime/crates/kapsl-engine-core/src"

BACKEND = re.compile(r"llama[-_. ]?cpp|vllm|sglang|transformers|onnx|\bort\b|_ort_|\bort_", re.I)

# ONNX is a model format too, and these files are about formats.
FORMAT_FILES = {
    "runtime/config/mod.rs",
    "runtime/model/model_path.rs",
    "runtime/model/package_manifest.rs",
}
FORMAT_NAME = re.compile(r"onnx", re.I)
FORMAT_WITH_BACKEND = re.compile(r"backend.*onnx|onnx.*backend", re.I)

# The operator's thread setting for GGUF models, which starts from llama.cpp's
# own default.
ALLOWED_NAMES = {"runtime/resources/cpu_threads.rs": {"LLAMA_CPP_DEFAULT_THREADS"}}

TOKEN = re.compile(
    r"""
      (?P<line>//[^\n]*)
    | (?P<block>/\*.*?\*/)
    | (?P<raw>b?r(?P<hashes>\#*)".*?"(?P=hashes))
    | (?P<text>b?"(?:\\.|[^"\\])*")
    | (?P<char>b?'(?:\\[^\n]{1,10}?|[^'\\\n])')
    """,
    re.S | re.X,
)
TEST_ITEM = re.compile(r"#\[(?:cfg\((?:test\)|all\(test\b|any\(test\b)|(?:tokio::)?test\b)")


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def without_comments(code):
    """`code` with its comments blanked, and a copy that has no text either."""

    def kept(match):
        comment = match.group("line") or match.group("block")
        return blank(match.group()) if comment else match.group()

    return TOKEN.sub(kept, code), TOKEN.sub(lambda match: blank(match.group()), code)


def without_tests(code, structure):
    """`code` with each item under a test attribute blanked."""
    position = 0
    while found := TEST_ITEM.search(structure, position):
        end = found.start()
        depth = 0
        while end < len(structure):
            character = structure[end]
            if character in "([{":
                depth += 1
            elif character in ")]}":
                depth -= 1
                if depth == 0 and character == "}":
                    break
            elif character in ";," and depth == 0:
                break
            end += 1
        code = code[: found.start()] + blank(code[found.start() : end + 1]) + code[end + 1 :]
        position = end + 1
    return code


def is_test_file(path):
    return (
        "tests" in path.parts[:-1] or path.name == "tests.rs" or path.name.endswith(("_tests.rs", "_fixture.rs"))
    )


def named_backends(path, code):
    """The lines of `code`, the file at `path`, that name a backend."""
    name = path.as_posix()
    kept, structure = without_comments(code)
    for number, line in enumerate(without_tests(kept, structure).splitlines(), start=1):
        checked = line
        for allowed in ALLOWED_NAMES.get(name, ()):
            checked = checked.replace(allowed, "")
        if name in FORMAT_FILES and not FORMAT_WITH_BACKEND.search(checked):
            checked = FORMAT_NAME.sub("", checked)
        if BACKEND.search(checked):
            yield number, line.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=pathlib.Path, default=SOURCE)
    source = parser.parse_args().source
    files = sorted(source.rglob("*.rs"))
    if not files:
        print(f"no Rust files under {source}", file=sys.stderr)
        return 1
    failed = False
    for file in files:
        path = file.relative_to(source)
        if is_test_file(path):
            continue
        for number, line in named_backends(path, file.read_text(encoding="utf-8")):
            failed = True
            print(f"{path.as_posix()}:{number}: names a backend: {line}", file=sys.stderr)
    if failed:
        print(
            "kapsl-engine-core serves every backend alike. Declare what it needs to know "
            "in the pack manifest (kapsl-pack-manifest) instead of naming the backend.",
            file=sys.stderr,
        )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
