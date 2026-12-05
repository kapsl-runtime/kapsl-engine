#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).with_name("managed_sglang_gpu_conformance.py")
SPEC = importlib.util.spec_from_file_location("managed_sglang_gpu_conformance", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


def ok(prompt_tokens=300, completion_tokens=128, seconds=1.0):
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    return (200, seconds, {"usage": usage})


class CompareOutputsTests(unittest.TestCase):
    def test_identical_outputs_pass(self):
        texts = [f"answer {index}" for index in range(len(probe.PROMPTS))]
        report = probe.compare_outputs(texts, list(texts))
        self.assertEqual(report["identical"], len(probe.PROMPTS))
        self.assertEqual(report["differences"], [])

    def test_a_difference_reports_where_it_starts(self):
        kapsl = [f"answer {index}" for index in range(len(probe.PROMPTS))]
        baseline = list(kapsl)
        baseline[3] = "answer 3, but longer"
        report = probe.compare_outputs(kapsl, baseline)
        self.assertEqual(report["identical"], len(probe.PROMPTS) - 1)
        self.assertEqual(report["differences"][0]["prompt"], 3)
        self.assertEqual(report["differences"][0]["common_prefix_chars"], len("answer 3"))

    def test_a_missing_output_is_an_error_not_a_pass(self):
        texts = ["same"] * len(probe.PROMPTS)
        with self.assertRaises(probe.ProbeError):
            probe.compare_outputs(texts[:-1], texts[:-1])

    def test_compare_command_fails_on_any_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texts = ["same"] * len(probe.PROMPTS)
            (root / "kapsl.json").write_text(json.dumps(texts), encoding="utf-8")
            (root / "baseline.json").write_text(
                json.dumps(texts[:-1] + ["different"]), encoding="utf-8"
            )
            with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                code = probe.main(
                    [
                        "compare",
                        "--kapsl",
                        str(root / "kapsl.json"),
                        "--baseline",
                        str(root / "baseline.json"),
                        "--out",
                        str(root / "report.json"),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertEqual(json.loads((root / "report.json").read_text())["identical"], 7)


class LoadSummaryTests(unittest.TestCase):
    def test_counts_tokens_and_failures(self):
        results = [ok(), ok(seconds=3.0), (503, 0.1, "no capacity"), ("error", 0.2, "reset")]
        summary = probe.summarize_load(results, concurrency=4, wall_seconds=4.0, max_tokens=128)
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(summary["failed"], 2)
        self.assertEqual(summary["completion_tokens"], 256)
        self.assertEqual(summary["out_tok_per_s"], 64.0)
        self.assertEqual(summary["prompt_tokens"], 300)
        self.assertEqual(summary["first_failures"][0], ["503", "no capacity"])

    def test_all_failed_has_no_latency(self):
        summary = probe.summarize_load([(500, 0.1, "x")], 1, 1.0, 16)
        self.assertEqual(summary["ok"], 0)
        self.assertIsNone(summary["lat_p50_s"])


class PrometheusTests(unittest.TestCase):
    TEXT = "\n".join(
        [
            "# HELP kapsl_kv_cache_sequences Active KV sequences",
            "# TYPE kapsl_kv_cache_sequences gauge",
            'kapsl_kv_cache_sequences{model="1"} 2',
            'kapsl_kv_cache_sequences{model="2"} 1',
            'kapsl_kv_cache_sequences_total{model="1"} 99',
            'kapsl_kv_cache_bytes_used{model="1"} 4096',
        ]
    )

    def test_sums_only_the_named_family(self):
        self.assertEqual(probe.prometheus_sum(self.TEXT, "kapsl_kv_cache_sequences"), 3.0)

    def test_unlabelled_sample(self):
        self.assertEqual(probe.prometheus_sum("kapsl_kv_cache_sequences 0", probe.LEASE_METRIC), 0.0)

    def test_absent_family_is_none_not_zero(self):
        self.assertIsNone(probe.prometheus_sum("other_metric 1", probe.LEASE_METRIC))


class LaunchArgsTests(unittest.TestCase):
    ARGV = [
        "/cache/0.3.2/sglang/cu130/bin/python",
        "-m",
        "kapsl_sglang_adapter.launch",
        "--model-path",
        "/state/model",
        "--served-model-name",
        "qwen",
        "--host",
        "127.0.0.1",
        "--port",
        "40123",
        "--max-total-tokens",
        "16384",
        "--context-length",
        "4096",
    ]

    def test_reads_pool_and_context(self):
        report = probe.launch_args(self.ARGV)
        self.assertEqual(report["max_total_tokens"], 16384)
        self.assertEqual(report["context_length"], 4096)
        self.assertEqual(report["python"], "/cache/0.3.2/sglang/cu130/bin/python")

    def test_context_is_optional(self):
        self.assertIsNone(probe.launch_args(self.ARGV[:-2])["context_length"])

    def test_refuses_another_command(self):
        argv = list(self.ARGV)
        argv[2] = "sglang.launch_server"
        with self.assertRaises(probe.ProbeError):
            probe.launch_args(argv)

    def test_refuses_an_unbounded_pool(self):
        argv = [part for part in self.ARGV if part not in ("--max-total-tokens", "16384")]
        with self.assertRaises(probe.ProbeError):
            probe.launch_args(argv)


class LauncherDiscoveryTests(unittest.TestCase):
    """A fake /proc: the runtime, Kapsl's launcher, and the workers SGLang forks
    from it, which inherit the launcher's command line."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()
        (self.proc / "self").mkdir()  # non-numeric entries are skipped
        self.process(100, 1, ["/opt/kapsl/kapsl", "run", "model.kapsl-bundle"])
        self.process(200, 100, LaunchArgsTests.ARGV)

    def process(self, pid, ppid, argv):
        entry = self.proc / str(pid)
        entry.mkdir()
        (entry / "cmdline").write_bytes(b"\0".join(part.encode() for part in argv) + b"\0")
        (entry / "status").write_text(f"Name:\tpython\nPid:\t{pid}\nPPid:\t{ppid}\n")

    def run_main(self, *argv):
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            return probe.main(list(argv))

    def test_finds_the_launcher_and_ignores_its_forked_workers(self):
        self.process(201, 200, LaunchArgsTests.ARGV)
        self.process(202, 201, LaunchArgsTests.ARGV)
        out = self.root / "launch.json"
        self.assertEqual(self.run_main("launch-args", "--proc-root", str(self.proc), "--out", str(out)), 0)
        report = json.loads(out.read_text())
        self.assertEqual(report["pid"], 200)
        self.assertEqual(report["max_total_tokens"], 16384)
        self.assertEqual(report["argv"], LaunchArgsTests.ARGV)

    def test_two_launchers_are_ambiguous(self):
        self.process(300, 100, LaunchArgsTests.ARGV)
        with self.assertRaises(probe.ProbeError):
            probe.find_launcher(self.proc)

    def test_no_launcher_is_an_error(self):
        (self.proc / "200" / "cmdline").write_bytes(b"/usr/bin/sleep\x00600\x00")
        with self.assertRaises(probe.ProbeError):
            probe.find_launcher(self.proc)

    def test_no_launcher_command_fails_while_one_is_running(self):
        self.assertEqual(self.run_main("no-launcher", "--proc-root", str(self.proc)), 1)
        (self.proc / "200" / "cmdline").write_bytes(b"")  # a zombie has an empty cmdline
        self.assertEqual(self.run_main("no-launcher", "--proc-root", str(self.proc)), 0)


if __name__ == "__main__":
    unittest.main()
