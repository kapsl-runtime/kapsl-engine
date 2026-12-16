#!/usr/bin/env python3
"""Checks of the backend neutrality script (certify-backend-neutrality.sh).

  unnamed BINARY NAME...           the engine binary holds none of the names
  plan PLAN.json BACKEND           a backend plan chose BACKEND's pack
  installed LIST.json BACKEND...   exactly these packs are installed and valid
  ready --base-url URL --model NAME...
                                   exit 0 once every model is served
  serve --base-url URL --model NAME... --adapter-process NAME --output FILE
                                   infer on every model, then unload them all
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

# The fake model echoes its input tensor.
ECHO_TEXT = b"hello"
REQUEST = {
    "input": {
        "shape": [len(ECHO_TEXT)],
        "dtype": "utf8",
        "data_base64": base64.b64encode(ECHO_TEXT).decode("ascii"),
    }
}


class CheckFailed(Exception):
    pass


def unnamed(binary: pathlib.Path, names: list[str]) -> None:
    data = binary.read_bytes()
    found = [name for name in names if name.encode("utf-8") in data]
    if found:
        raise CheckFailed(f"the engine binary names {', '.join(found)}")


def plan(path: pathlib.Path, backend: str) -> None:
    chosen = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "selected_backend": backend,
        "profile": "cpu",
        "policy": backend,
        "policy_source": "package",
        "installed": False,
        "download_required": True,
        "external_process": backend == "fake-managed",
    }
    wrong = {
        key: chosen.get(key) for key, value in expected.items() if chosen.get(key) != value
    }
    if wrong:
        raise CheckFailed(f"the plan for {backend} differs in {wrong}")


def installed(path: pathlib.Path, backends: list[str]) -> None:
    entries = json.loads(path.read_text(encoding="utf-8"))
    valid = sorted(
        (entry["backend"], entry["profile"]) for entry in entries if entry["valid"]
    )
    expected = sorted((backend, "cpu") for backend in backends)
    if valid != expected or len(entries) != len(expected):
        raise CheckFailed(f"installed packs are {entries}, expected valid {expected}")


def call(method: str, url: str, body: Any = None, timeout: float = 30.0) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise CheckFailed(f"{method} {url} answered {error.code}: {detail}") from error


def served(base_url: str) -> dict[str, dict[str, Any]]:
    """The models the engine serves, by name."""
    return {model["name"]: model for model in call("GET", f"{base_url}/api/models")}


def ready(base_url: str, names: list[str]) -> bool:
    try:
        models = served(base_url)
    except (CheckFailed, OSError, ValueError):
        return False
    return all(
        name in models and models[name].get("healthy") and not models[name].get("load_error")
        for name in names
    )


def adapter_processes(name: str) -> list[str]:
    """The running processes of the managed pack's adapter."""
    if sys.platform == "win32":
        listing = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH", "/FI", f"IMAGENAME eq {name}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return [line for line in listing.splitlines() if name.lower() in line.lower()]
    listing = subprocess.run(
        ["ps", "-A", "-o", "pid=,args="], check=True, capture_output=True, text=True
    ).stdout
    return [
        line.strip()
        for line in listing.splitlines()
        if f"/{name} " in f"{line} " and "--kapsl-managed-protocol" in line
    ]


def echoed(answer: Any) -> bool:
    """Whether an inference answer carries the request's bytes back."""
    if isinstance(answer, dict):
        if answer.get("data_base64") == REQUEST["input"]["data_base64"]:
            return True
        if answer.get("data") == list(ECHO_TEXT):
            return True
        return any(echoed(value) for value in answer.values())
    if isinstance(answer, list):
        return any(echoed(value) for value in answer)
    return False


def serve(args: argparse.Namespace) -> None:
    base_url = args.base_url.rstrip("/")
    results: dict[str, Any] = {"models": {}}
    models = served(base_url)
    missing = [name for name in args.model if name not in models]
    if missing:
        raise CheckFailed(f"the engine does not serve {', '.join(missing)}")

    for name in args.model:
        model_id = models[name]["id"]
        answer = call("POST", f"{base_url}/api/models/{model_id}/infer", REQUEST)
        if not echoed(answer):
            raise CheckFailed(f"{name} did not echo its input: {answer}")
        results["models"][name] = {"id": model_id, "answer": answer}

    running = adapter_processes(args.adapter_process)
    if len(running) != 1:
        raise CheckFailed(
            f"expected one {args.adapter_process} process while its model is loaded, "
            f"found {running}"
        )
    results["adapter_while_loaded"] = running

    for name in args.model:
        call("POST", f"{base_url}/api/models/{results['models'][name]['id']}/remove", {})
    left = [name for name in args.model if name in served(base_url)]
    if left:
        raise CheckFailed(f"still served after removal: {', '.join(left)}")

    deadline = time.monotonic() + args.exit_timeout
    while (running := adapter_processes(args.adapter_process)) and time.monotonic() < deadline:
        time.sleep(0.5)
    if running:
        raise CheckFailed(
            f"{args.adapter_process} still runs after its model was unloaded: {running}"
        )
    results["adapter_after_unload"] = running
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("unnamed")
    command.add_argument("binary", type=pathlib.Path)
    command.add_argument("names", nargs="+")
    command = commands.add_parser("plan")
    command.add_argument("plan", type=pathlib.Path)
    command.add_argument("backend")
    command = commands.add_parser("installed")
    command.add_argument("listing", type=pathlib.Path)
    command.add_argument("backends", nargs="+")
    for name in ("ready", "serve"):
        command = commands.add_parser(name)
        command.add_argument("--base-url", required=True)
        command.add_argument("--model", action="append", required=True)
        if name == "serve":
            command.add_argument("--adapter-process", required=True)
            command.add_argument("--exit-timeout", type=float, default=30.0)
            command.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "unnamed":
            unnamed(args.binary, args.names)
        elif args.command == "plan":
            plan(args.plan, args.backend)
        elif args.command == "installed":
            installed(args.listing, args.backends)
        elif args.command == "ready":
            return 0 if ready(args.base_url.rstrip("/"), args.model) else 1
        else:
            serve(args)
    except CheckFailed as error:
        print(f"backend neutrality: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
