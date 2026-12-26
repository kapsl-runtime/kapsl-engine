#!/usr/bin/env python3
import pathlib
import unittest

import check_core_backend_names as check


def lines(code, path="runtime/model/load_plan.rs"):
    return [number for number, _ in check.named_backends(pathlib.PurePosixPath(path), code)]


class NamedBackends(unittest.TestCase):
    def test_code_that_names_a_backend(self):
        for code in (
            'if pack.backend == "onnx" {}',
            'const LABEL: &str = "llama-cpp";',
            "fn vllm_replicas() {}",
            "const ONNX_POOL_FLOOR: u64 = 1;",
            'match id { "sglang" => 1, _ => 0 }',
            'let name = r#"transformers"#;',
            "let ort_sessions = 4;",
        ):
            with self.subTest(code=code):
                self.assertEqual(lines(code), [1])

    def test_comments_and_other_words(self):
        self.assertEqual(lines("// vllm\n/* onnx\n sglang */ fn a() {}\n/// ORT\nfn b() {}"), [])
        self.assertEqual(lines("fn sort_by_port(abort: bool) {}"), [])

    def test_tests_may_name_backends(self):
        code = """
#[cfg(test)]
mod tests {
    fn a() { let brace = "}"; let quote = '"'; let id = "vllm"; }
}
#[cfg(test)]
use crate::vllm;
#[test]
fn onnx() {}
#[cfg(all(test, feature = "gpu-device-pool"))]
mod gpu { const A: &str = "onnx"; }
fn after<'a>(id: &'a str) -> bool { id == "sglang" }
"""
        self.assertEqual(lines(code), [12])

    def test_a_negated_test_attribute_is_not_a_test(self):
        self.assertEqual(lines('#[cfg(not(test))]\nconst A: &str = "vllm";'), [2])

    def test_onnx_is_a_model_format_in_the_files_about_formats(self):
        path = "runtime/model/package_manifest.rs"
        self.assertEqual(lines('matches!(format, "onnx" | "gguf")', path), [])
        self.assertEqual(lines('if pack.backend == "onnx" {}', path), [1])
        self.assertEqual(lines('if id == "vllm" {}', path), [1])


if __name__ == "__main__":
    unittest.main()
