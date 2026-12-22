#!/usr/bin/env python3
"""Tests the placement smoke against a stand-in for the engine."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
MODULE_PATH = SCRIPT_DIR / "smoke-pack-placement.py"
SPEC = importlib.util.spec_from_file_location("smoke_pack_placement", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = smoke
SPEC.loader.exec_module(smoke)

# A virtual environment's python.exe on Windows starts the real interpreter as
# a child, which would show every process twice.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable

# Serves the two routes the smoke reads. With `--placement process` it starts
# itself once more as `pack-runner`, the way the engine starts its runner, and
# that process lives until its input closes.
FAKE_ENGINE = r'''
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

arguments = sys.argv[1:]
behaviour = os.environ.get("FAKE_ENGINE", "")
if arguments[0] == "pack-runner":
    if behaviour == "runner-outlives-engine":
        time.sleep(120)
    else:
        sys.stdin.read()
    sys.exit(0)

placement = None
if "--placement" in arguments:
    placement = arguments[arguments.index("--placement") + 1]
port = int(arguments[arguments.index("--metrics-port") + 1])
if placement == "process" and behaviour != "no-runner":
    runner = subprocess.Popen([sys.executable, __file__, "pack-runner"], stdin=subprocess.PIPE)
shown = "native" if behaviour == "placement-ignored" else placement or "native"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        model = {"id": 0, "status": "active", "healthy": True}
        if behaviour != "no-replica":
            model["replica"] = {"placement": shown, "stage": "ready", "reason": None}
        self.reply([model])

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tensor = dict(request["input"])
        if behaviour == "process-answers-differently" and placement == "process":
            tensor["data"] = [byte ^ 1 for byte in tensor["data"]]
        self.reply({"output": tensor})


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class PlacementSmokeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.engine = self.root / "fake_engine.py"
        self.engine.write_text(FAKE_ENGINE, encoding="utf-8")
        grace = smoke.RUNNER_EXIT_SECONDS
        self.addCleanup(setattr, smoke, "RUNNER_EXIT_SECONDS", grace)

    def check(self, behaviour: str = "") -> dict:
        port = free_port()
        config = {
            "identity": {"model_path": str(self.root / "model.aimod")},
            "workload": {"model_id": 0, "timeout_seconds": 10, "readiness_timeout_seconds": 30},
            "payloads": [
                {
                    "id": "identity",
                    "request": {
                        "input": {"shape": [1, 2], "dtype": "float32", "data": [0, 0, 128, 63, 0, 0, 0, 64]}
                    },
                }
            ],
            "candidate": {
                "base_url": f"http://127.0.0.1:{port}",
                "command": [
                    PYTHON,
                    str(self.engine),
                    "run",
                    "--model",
                    "{model_path}",
                    "--metrics-port",
                    str(port),
                    "--socket",
                    "{output_dir}/kapsl.sock",
                ],
                "cwd": str(self.root),
                "env": {"FAKE_ENGINE": behaviour},
            },
        }
        output_dir = self.root / "evidence"
        report = smoke.check(config, output_dir)
        self.assertEqual(report, json.loads((output_dir / "placement-smoke.json").read_text(encoding="utf-8")))
        self.assertEqual(smoke.pack_runners(Path(PYTHON).name), [])
        return report

    def test_one_model_answers_the_same_in_both_placements(self):
        report = self.check()
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["status"], "passed")
        default, process = report["runs"]
        self.assertEqual((default["run"], default["placement_asked"]), ("default", None))
        self.assertEqual((process["run"], process["placement_asked"]), ("process", "process"))
        self.assertEqual(default["replica"]["placement"], "native")
        self.assertEqual(process["replica"]["placement"], "process")
        self.assertEqual((default["pack_runners"], process["pack_runners"]), (0, 1))
        self.assertEqual((default["pack_runners_left"], process["pack_runners_left"]), (0, 0))
        self.assertEqual(default["answers"], process["answers"])
        self.assertEqual(default["answers"]["identity"]["byte_len"], 8)
        for name in ("default", "process"):
            self.assertTrue((self.root / "evidence" / f"placement-{name}.log").is_file())

    def test_a_different_answer_fails(self):
        report = self.check("process-answers-differently")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failures"], ["the process run answered differently from the default run"])

    def test_an_ignored_placement_fails(self):
        report = self.check("placement-ignored")
        self.assertEqual(
            report["failures"], ["process: the model list shows placement 'native', expected 'process'"]
        )

    def test_a_model_list_without_the_replica_fails(self):
        report = self.check("no-replica")
        self.assertEqual(
            report["failures"],
            [
                "default: the model list shows no `replica` for an active model",
                "process: the model list shows no `replica` for an active model",
            ],
        )

    def test_a_process_placement_without_a_runner_fails(self):
        report = self.check("no-runner")
        self.assertEqual(
            report["failures"], ["process: 0 pack runner(s) alive while the model is ready, expected 1"]
        )

    def test_a_runner_that_outlives_the_engine_fails_and_is_ended(self):
        smoke.RUNNER_EXIT_SECONDS = 1.0
        report = self.check("runner-outlives-engine")
        self.assertEqual(len(report["failures"]), 1)
        self.assertRegex(report["failures"][0], r"^process: 1 pack runner\(s\) outlived the engine: \[\d+\]$")
        self.assertEqual(report["runs"][1]["pack_runners_left"], 1)

    def test_an_engine_that_does_not_start_fails(self):
        self.engine.write_text("raise SystemExit(3)\n", encoding="utf-8")
        report = self.check()
        self.assertEqual(
            report["failures"],
            [
                "default: the engine exited with status 3 before the model was active",
                "process: the engine exited with status 3 before the model was active",
            ],
        )

    def test_the_answer_is_read_from_each_shape_the_engine_returns(self):
        raw = bytes([0, 0, 128, 63])
        expected = smoke.answer_bytes({"shape": [1], "dtype": "Float32", "data": list(raw)})
        self.assertEqual(expected["dtype"], "float32")
        self.assertEqual(expected["byte_len"], 4)
        encoded = "AACAPw=="
        self.assertEqual(smoke.answer_bytes({"output": {"shape": [1], "dtype": "float32", "data": encoded}}), expected)
        self.assertEqual(smoke.answer_bytes({"shape": [1], "dtype": "float32", "data_base64": encoded}), expected)
        with self.assertRaises(smoke.SmokeError):
            smoke.answer_bytes({"shape": [1], "dtype": "float32"})


if __name__ == "__main__":
    unittest.main()
