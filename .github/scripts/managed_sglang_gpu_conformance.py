#!/usr/bin/env python3
"""HTTP probe for the managed-SGLang signed-pack qualification.

certify-managed-sglang-pack.sh launches the candidate runtime and, later, a
plain SGLang server from the same installed pack. This probe only drives
public OpenAI-compatible HTTP traffic, reads Prometheus text, and parses the
SGLang command line Kapsl generated. Standard library only.

  outputs     eight fixed greedy prompts, one at a time
  compare     Kapsl outputs against plain SGLang; fails unless identical
  load        N requests at concurrency C; fails on any non-200
  leases      wait until no KV capacity lease is held; fails on timeout
  launch-args find the launcher Kapsl started; read its pool and context
  no-launcher fail if any managed-SGLang process is still running
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

PROMPTS = (
    "Write one sentence about the sea.",
    "List three prime numbers and say why they are prime.",
    "Explain what a hash table is in two sentences.",
    "Translate 'good morning, how are you?' into French and Spanish.",
    "What is 17 times 23? Show the steps.",
    "Describe the colour blue to someone who has never seen it.",
    "Give a short recipe for scrambled eggs.",
    "Name the planets of the solar system in order from the sun.",
)
GREEDY_MAX_TOKENS = 48
LEASE_METRIC = "kapsl_kv_cache_sequences"
LAUNCH_MODULE = "kapsl_sglang_adapter.launch"


class ProbeError(RuntimeError):
    """A qualification gate failed."""


def post_chat(base: str, body: dict[str, Any], timeout: float = 600.0) -> tuple[Any, float, Any]:
    request = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"content-type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, time.monotonic() - started, json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read()[:400].decode("utf-8", "replace")
        return error.code, time.monotonic() - started, detail
    except Exception as error:  # noqa: BLE001 - every outcome is evidence
        return "error", time.monotonic() - started, repr(error)[:400]


def flush_prefix_cache(base: str) -> bool:
    """Greedy text depends on whether a prompt hits SGLang's prefix cache, so a
    plain server is compared cold. Kapsl's API has no such endpoint and its
    server is compared first, before any other traffic."""
    request = urllib.request.Request(base.rstrip("/") + "/flush_cache", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return 200 <= response.status < 300
    except Exception:  # noqa: BLE001 - absent endpoint or busy server
        return False


def greedy_outputs(base: str, model: str) -> list[str]:
    texts = []
    for prompt in PROMPTS:
        status, _seconds, data = post_chat(
            base,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": GREEDY_MAX_TOKENS,
                "temperature": 0,
                "seed": 7,
            },
        )
        if status != 200:
            raise ProbeError(f"greedy prompt {len(texts)} answered {status}: {data}")
        texts.append(data["choices"][0]["message"]["content"])
    return texts


def compare_outputs(kapsl: Sequence[str], baseline: Sequence[str]) -> dict[str, Any]:
    if len(kapsl) != len(PROMPTS) or len(baseline) != len(PROMPTS):
        raise ProbeError(
            f"expected {len(PROMPTS)} outputs on each side, got {len(kapsl)} and {len(baseline)}"
        )
    differences = []
    for index, (left, right) in enumerate(zip(kapsl, baseline)):
        if left != right:
            prefix = 0
            while prefix < min(len(left), len(right)) and left[prefix] == right[prefix]:
                prefix += 1
            differences.append(
                {
                    "prompt": index,
                    "common_prefix_chars": prefix,
                    "kapsl": left[prefix : prefix + 60],
                    "baseline": right[prefix : prefix + 60],
                }
            )
    return {
        "prompts": len(PROMPTS),
        "identical": len(PROMPTS) - len(differences),
        "differences": differences,
    }


def summarize_load(
    results: Iterable[tuple[Any, float, Any]], concurrency: int, wall_seconds: float, max_tokens: int
) -> dict[str, Any]:
    results = list(results)
    ok = [result for result in results if result[0] == 200]
    failures = [result for result in results if result[0] != 200]
    completion = sum(int(result[2]["usage"]["completion_tokens"]) for result in ok)
    latencies = sorted(result[1] for result in ok)
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "ok": len(ok),
        "failed": len(failures),
        "max_tokens": max_tokens,
        "prompt_tokens": int(ok[0][2]["usage"]["prompt_tokens"]) if ok else 0,
        "completion_tokens": completion,
        "wall_s": round(wall_seconds, 2),
        "out_tok_per_s": round(completion / wall_seconds, 1) if wall_seconds > 0 else 0.0,
        "lat_p50_s": round(latencies[len(latencies) // 2], 2) if latencies else None,
        "lat_max_s": round(latencies[-1], 2) if latencies else None,
        "first_failures": [[str(status), str(detail)[:300]] for status, _s, detail in failures[:3]],
    }


def run_load(
    base: str, model: str, concurrency: int, requests: int, words: int, max_tokens: int
) -> dict[str, Any]:
    text = " ".join(f"lighthouse{index % 97}" for index in range(words))

    def one(index: int) -> tuple[Any, float, Any]:
        return post_chat(
            base,
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": f"[{index}] Summarize the following text. {text}"}
                ],
                "max_tokens": max_tokens,
                "temperature": 0,
                "ignore_eos": True,
            },
        )

    started = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(one, range(requests)))
    return summarize_load(results, concurrency, time.monotonic() - started, max_tokens)


def prometheus_sum(text: str, metric: str) -> float | None:
    """Sum every sample of one metric family; None when it is absent."""
    total = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_end = len(metric)
        if not line.startswith(metric) or line[name_end : name_end + 1] not in ("{", " "):
            continue
        value = line.rsplit(None, 1)[-1]
        total = (total or 0.0) + float(value)
    return total


def wait_for_no_leases(metrics_url: str, timeout_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    samples = []
    while True:
        with urllib.request.urlopen(metrics_url, timeout=30) as response:
            held = prometheus_sum(response.read().decode("utf-8", "replace"), LEASE_METRIC)
        samples.append(held)
        if held is None:
            raise ProbeError(f"{metrics_url} does not expose {LEASE_METRIC}")
        if held == 0:
            return {"metric": LEASE_METRIC, "held": 0, "polls": len(samples)}
        if time.monotonic() >= deadline:
            raise ProbeError(
                f"{held:g} KV capacity leases still held {timeout_seconds:g}s after the load"
            )
        time.sleep(2)


def launch_args(argv: Sequence[str]) -> dict[str, Any]:
    """Read the pool and context settings Kapsl passed to SGLang.

    The baseline reuses them, so plain SGLang runs with the engine settings
    Kapsl chose rather than a copy that could drift.
    """
    if LAUNCH_MODULE not in argv:
        raise ProbeError(f"command line is not the managed-SGLang launcher: {list(argv)!r}")

    def value(flag: str) -> str | None:
        if flag not in argv:
            return None
        index = argv.index(flag)
        if index + 1 >= len(argv):
            raise ProbeError(f"{flag} has no value")
        return argv[index + 1]

    total_tokens = value("--max-total-tokens")
    if total_tokens is None or not total_tokens.isdigit() or int(total_tokens) <= 0:
        raise ProbeError("managed SGLang was started without a positive --max-total-tokens")
    context = value("--context-length")
    if context is not None and (not context.isdigit() or int(context) <= 0):
        raise ProbeError(f"invalid --context-length {context!r}")
    return {
        "python": argv[0],
        "max_total_tokens": int(total_tokens),
        "context_length": int(context) if context is not None else None,
    }


def launcher_processes(proc_root: Path) -> dict[int, tuple[list[str], int]]:
    """Every live process running the managed-SGLang launcher: pid -> (argv, ppid).

    Reads /proc directly; the GPU job's CUDA container ships without procps.
    """
    found = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:  # exited while scanning, or not ours to read
            continue
        argv = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        if LAUNCH_MODULE not in argv:
            continue
        ppid = next(
            (int(line.split()[1]) for line in status.splitlines() if line.startswith("PPid:")), 0
        )
        found[int(entry.name)] = (argv, ppid)
    return found


def find_launcher(proc_root: Path) -> tuple[int, list[str]]:
    """The one launcher Kapsl started. SGLang forks workers that inherit the
    launcher's command line; those have a launcher as their parent."""
    processes = launcher_processes(proc_root)
    roots = sorted(pid for pid, (_argv, ppid) in processes.items() if ppid not in processes)
    if len(roots) != 1:
        raise ProbeError(f"expected one managed-SGLang launcher process, found {roots!r}")
    return roots[0], processes[roots[0]][0]


def write_json(path: str, document: Any) -> None:
    Path(path).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    outputs_parser = commands.add_parser("outputs")
    outputs_parser.add_argument("--base", required=True)
    outputs_parser.add_argument("--model", required=True)
    outputs_parser.add_argument("--flush-cache", action="store_true")
    outputs_parser.add_argument("--out", required=True)

    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--kapsl", required=True)
    compare_parser.add_argument("--baseline", required=True)
    compare_parser.add_argument("--out", required=True)

    load_parser = commands.add_parser("load")
    load_parser.add_argument("--base", required=True)
    load_parser.add_argument("--model", required=True)
    load_parser.add_argument("--concurrency", type=int, required=True)
    load_parser.add_argument("--requests", type=int, required=True)
    load_parser.add_argument("--words", type=int, required=True)
    load_parser.add_argument("--max-tokens", type=int, required=True)
    load_parser.add_argument("--out", required=True)

    leases_parser = commands.add_parser("leases")
    leases_parser.add_argument("--metrics-url", required=True)
    leases_parser.add_argument("--timeout", type=float, default=90.0)
    leases_parser.add_argument("--out", required=True)

    args_parser = commands.add_parser("launch-args")
    args_parser.add_argument("--proc-root", default="/proc")
    args_parser.add_argument("--out", required=True)

    gone_parser = commands.add_parser("no-launcher")
    gone_parser.add_argument("--proc-root", default="/proc")

    args = parser.parse_args(argv)
    try:
        if args.command == "outputs":
            if args.flush_cache and not flush_prefix_cache(args.base):
                raise ProbeError(f"{args.base} did not flush its prefix cache")
            texts = greedy_outputs(args.base, args.model)
            write_json(args.out, texts)
            print(f"outputs: {len(texts)}/{len(PROMPTS)} -> {args.out}")
        elif args.command == "compare":
            report = compare_outputs(
                json.loads(Path(args.kapsl).read_text(encoding="utf-8")),
                json.loads(Path(args.baseline).read_text(encoding="utf-8")),
            )
            write_json(args.out, report)
            print(f"compare: {report['identical']}/{report['prompts']} identical")
            if report["differences"]:
                raise ProbeError(f"greedy outputs differ from plain SGLang: {report['differences']}")
        elif args.command == "load":
            summary = run_load(
                args.base, args.model, args.concurrency, args.requests, args.words, args.max_tokens
            )
            write_json(args.out, summary)
            print("load", json.dumps(summary, sort_keys=True))
            if summary["failed"]:
                raise ProbeError(
                    f"{summary['failed']}/{summary['requests']} requests failed at concurrency "
                    f"{args.concurrency}: {summary['first_failures']}"
                )
        elif args.command == "leases":
            report = wait_for_no_leases(args.metrics_url, args.timeout)
            write_json(args.out, report)
            print(f"leases: none held after {report['polls']} polls")
        elif args.command == "launch-args":
            pid, argv = find_launcher(Path(args.proc_root))
            report = launch_args(argv) | {"pid": pid, "argv": argv}
            write_json(args.out, report)
            print("launch-args", json.dumps(report, sort_keys=True))
        elif args.command == "no-launcher":
            left = sorted(launcher_processes(Path(args.proc_root)))
            if left:
                raise ProbeError(f"managed-SGLang processes outlived the runtime: {left!r}")
    except ProbeError as error:
        print(f"managed-SGLang qualification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
