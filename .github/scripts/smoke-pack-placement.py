#!/usr/bin/env python3
"""One backend pack, two placements.

Starts the engine twice on one model package: first as the package asks, then
with `--placement process`. Each time it waits for the model to be active,
reads where the model list says the replica runs, counts the engine's pack
runners, and sends the same requests. Both runs must return the same bytes.
When the engine has stopped, no pack runner may be left behind.

It reads the configuration the ORT CPU certifier writes for its parity
harness, so the engine starts with the command and environment of that check.
Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# What the engine's own executable is started with to serve a pack from a
# process of its own (`RUNNER_COMMAND` in kapsl-managed-host).
RUNNER_COMMAND = "pack-runner"

# Name of the run, the `--placement` value (None: the flag is left out), the
# placement the model list must show, and how many pack runners must be alive
# while the model is ready.
RUNS = (
    ("default", None, "native", 0),
    ("process", "process", "process", 1),
)

STOP_SECONDS = 30.0
RUNNER_EXIT_SECONDS = 15.0


class SmokeError(Exception):
    pass


def http_json(url: str, timeout: float, body: Any = None) -> Any:
    data = None
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1000]
        raise SmokeError(f"{url} returned {error.code}: {detail}") from error
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
        raise SmokeError(f"{url} failed: {error}") from error


def listed_model(base_url: str, model_id: int, timeout: float) -> dict[str, Any]:
    models = http_json(f"{base_url}/api/models", timeout)
    if isinstance(models, dict):
        models = models.get("models", models.get("data", []))
    if not isinstance(models, list):
        raise SmokeError("/api/models did not return a list")
    for model in models:
        if isinstance(model, dict) and str(model.get("id")) == str(model_id):
            return model
    raise SmokeError(f"model {model_id} is not in /api/models")


def wait_active(
    base_url: str, model_id: int, timeout: float, engine: subprocess.Popen[Any]
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last = "no answer yet"
    while time.monotonic() < deadline:
        if engine.poll() is not None:
            raise SmokeError(f"the engine exited with status {engine.returncode} before the model was active")
        try:
            model = listed_model(base_url, model_id, 2.0)
            if model.get("status") == "active" and model.get("healthy", True):
                return model
            last = f"status={model.get('status')} healthy={model.get('healthy')}"
        except SmokeError as error:
            last = str(error)
        time.sleep(0.05)
    raise SmokeError(f"the model was not active within {timeout:.0f} s: {last}")


def answer_bytes(response: Any) -> dict[str, Any]:
    """The tensor of an inference response: shape, dtype and its bytes."""
    if not isinstance(response, dict):
        raise SmokeError("the inference response is not an object")
    if isinstance(response.get("output"), dict):
        response = response["output"]
    raw: bytes | None = None
    encoded = response.get("data_base64")
    data = response.get("data")
    try:
        if isinstance(encoded, str):
            raw = base64.b64decode(encoded, validate=True)
        elif isinstance(data, list):
            raw = bytes(data)
        elif isinstance(data, str):
            raw = base64.b64decode(data, validate=True)
    except (TypeError, ValueError) as error:
        raise SmokeError(f"the inference response holds no readable bytes: {error}") from error
    if raw is None:
        raise SmokeError("the inference response holds no tensor bytes")
    return {
        "shape": response.get("shape"),
        "dtype": str(response.get("dtype", "")).lower(),
        "byte_len": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def process_lines() -> list[tuple[int, str]]:
    """Every process on this machine as (pid, command line)."""
    if os.name == "nt":
        script = (
            "Get-CimInstance Win32_Process | "
            "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
        )
        command = ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]
        separator = "\t"
    else:
        command = ["ps", "-A", "-ww", "-o", "pid=,args="]
        separator = None
    listing = subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    lines = []
    for line in listing.stdout.splitlines():
        parts = line.strip().split(separator, 1)
        if len(parts) == 2 and parts[0].strip().isdigit():
            lines.append((int(parts[0]), parts[1]))
    return lines


def pack_runners(engine_name: str) -> list[int]:
    """Pids of the engine executable started as a pack runner."""
    runners = []
    for pid, command_line in process_lines():
        if pid == os.getpid():
            continue
        words = command_line.replace('"', " ").split()
        if RUNNER_COMMAND in words and engine_name in command_line:
            runners.append(pid)
    return runners


def stop_engine(engine: subprocess.Popen[Any]) -> str | None:
    """Stops the engine and says what went wrong, if anything.

    Unix: SIGTERM to the engine alone, which must then take its replicas down
    and exit. Windows has no such signal for a process without a console of
    its own: the engine is ended outright, and a pack runner has to notice
    that its engine is gone.
    """
    if engine.poll() is not None:
        return None
    if os.name == "nt":
        engine.kill()
        engine.wait(timeout=STOP_SECONDS)
        return None
    engine.send_signal(signal.SIGTERM)
    try:
        engine.wait(timeout=STOP_SECONDS)
    except subprocess.TimeoutExpired:
        engine.kill()
        engine.wait(timeout=STOP_SECONDS)
        return f"the engine did not exit within {STOP_SECONDS:.0f} s of SIGTERM"
    return None


def runners_left(engine_name: str) -> list[int]:
    """Pack runners still alive once the engine is gone, after a short grace."""
    deadline = time.monotonic() + RUNNER_EXIT_SECONDS
    left = pack_runners(engine_name)
    while left and time.monotonic() < deadline:
        time.sleep(0.25)
        left = pack_runners(engine_name)
    for pid in left:
        try:
            os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
        except OSError:
            pass
    return left


def run_once(
    config: dict[str, Any],
    output_dir: Path,
    name: str,
    flag: str | None,
    shown: str,
    runners_expected: int,
) -> dict[str, Any]:
    variant = config["candidate"]
    workload = config["workload"]
    base_url = str(variant["base_url"]).rstrip("/")
    model_id = int(workload["model_id"])
    request_timeout = float(workload["timeout_seconds"])
    replacements = {
        "model_path": str(config["identity"]["model_path"]),
        "output_dir": str(output_dir),
    }
    command = [str(argument).format_map(replacements) for argument in variant["command"]]
    if flag is not None:
        command += ["--placement", flag]
    engine_name = Path(command[0]).name
    environment = os.environ.copy()
    environment.update(variant["env"])

    result: dict[str, Any] = {"run": name, "placement_asked": flag, "failures": []}
    failures: list[str] = result["failures"]
    stray = pack_runners(engine_name)
    if stray:
        raise SmokeError(f"pack runners were alive before the {name} run: {stray}")

    log_path = output_dir / f"placement-{name}.log"
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        engine = subprocess.Popen(
            command,
            cwd=variant["cwd"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            started = time.monotonic()
            model = wait_active(
                base_url, model_id, float(workload["readiness_timeout_seconds"]), engine
            )
            result["startup_seconds"] = round(time.monotonic() - started, 3)

            replica = model.get("replica")
            result["replica"] = replica
            if not isinstance(replica, dict):
                failures.append("the model list shows no `replica` for an active model")
            else:
                if replica.get("placement") != shown:
                    failures.append(
                        f"the model list shows placement {replica.get('placement')!r}, expected {shown!r}"
                    )
                if replica.get("stage") != "ready":
                    failures.append(
                        f"the model list shows stage {replica.get('stage')!r}, expected 'ready'"
                    )

            runners = pack_runners(engine_name)
            result["pack_runners"] = len(runners)
            if len(runners) != runners_expected:
                failures.append(
                    f"{len(runners)} pack runner(s) alive while the model is ready, expected {runners_expected}"
                )

            answers = {}
            for payload in config["payloads"]:
                response = http_json(
                    f"{base_url}/api/models/{model_id}/infer", request_timeout, payload["request"]
                )
                answers[str(payload["id"])] = answer_bytes(response)
            result["answers"] = answers
        except SmokeError as error:
            failures.append(str(error))
        finally:
            if engine.poll() is not None and not failures:
                failures.append(f"the engine exited on its own with status {engine.returncode}")
            stop_failure = stop_engine(engine)
            if stop_failure:
                failures.append(stop_failure)

    left = runners_left(engine_name)
    result["pack_runners_left"] = len(left)
    if left:
        failures.append(f"{len(left)} pack runner(s) outlived the engine: {left}")
    socket_path = output_dir / "kapsl.sock"
    if socket_path.exists():
        socket_path.unlink()
    return result


def check(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Runs the model in every placement of `RUNS` and reports what it saw."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    results = []
    for name, flag, shown, runners_expected in RUNS:
        try:
            result = run_once(config, output_dir, name, flag, shown, runners_expected)
        except (SmokeError, OSError, subprocess.SubprocessError) as error:
            result = {"run": name, "placement_asked": flag, "failures": [str(error)]}
        results.append(result)
        failures += [f"{name}: {failure}" for failure in result["failures"]]

    first, *others = results
    for other in others:
        if first.get("answers") is None or other.get("answers") is None:
            continue
        if first["answers"] != other["answers"]:
            failures.append(
                f"the {other['run']} run answered differently from the {first['run']} run"
            )

    report = {
        "schema_version": 1,
        "status": "failed" if failures else "passed",
        "runs": results,
        "failures": failures,
    }
    (output_dir / "placement-smoke.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    arguments = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    arguments.add_argument("--config", required=True, type=Path, help="the certifier's parity configuration")
    arguments.add_argument("--output-dir", required=True, type=Path, help="where logs and the result are written")
    options = arguments.parse_args()

    config = json.loads(options.config.read_text(encoding="utf-8"))
    report = check(config, options.output_dir)
    if report["failures"]:
        for failure in report["failures"]:
            print(f"placement smoke: {failure}", file=sys.stderr)
        return 1
    print(f"placement smoke passed: {', '.join(run['run'] for run in report['runs'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
