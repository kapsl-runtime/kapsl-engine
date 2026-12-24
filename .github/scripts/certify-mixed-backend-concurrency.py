#!/usr/bin/env python3
"""Exercise llama.cpp and managed vLLM concurrently through one Kapsl runtime."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from managed_vllm_gpu_conformance import parse_prometheus


METRICS_SAMPLE_INTERVAL_SECONDS = 0.01
METRICS_REQUEST_TIMEOUT_SECONDS = 2.0
RELEASE_TIMEOUT_SECONDS = 10.0
# A llama.cpp model runs from its signed pack, and the device pool labels the
# pack's allocations with the pack id: `llama-cpp:<model>:<replica>:<class>`.
LLAMA_POOL_OWNER = "llama-cpp"


@dataclass(frozen=True)
class PromptCase:
    prompt: str
    expected: re.Pattern[str]


CASES = (
    PromptCase("Reply with only the result of 2 + 3.", re.compile(r"\b5\b")),
    PromptCase(
        "What is the capital of France? Reply in one short sentence.",
        re.compile(r"\bParis\b", re.IGNORECASE),
    ),
    PromptCase(
        "Name the planet humans live on. Reply with one word.",
        re.compile(r"\bEarth\b", re.IGNORECASE),
    ),
    PromptCase(
        "What color is a clear daytime sky? Reply with one word.",
        re.compile(r"\bblue\b", re.IGNORECASE),
    ),
)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot calculate a percentile of an empty sample")
    rank = (len(ordered) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def request_once(
    base_url: str,
    backend: str,
    model: str,
    case: PromptCase,
    barrier: threading.Barrier,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": case.prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 1234,
            "stream": False,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    barrier.wait(timeout=timeout)
    started = time.perf_counter()
    error_message: str | None = None
    content = ""
    status: int | None = None
    try:
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = json.loads(response.read())
        content = str(body["choices"][0]["message"]["content"])
    except urllib.error.HTTPError as error:
        status = error.code
        error_message = error.read().decode("utf-8", errors="replace")[:1000]
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        error_message = str(error)
    finished = time.perf_counter()
    semantically_valid = error_message is None and bool(case.expected.search(content))
    return {
        "backend": backend,
        "model": model,
        "prompt": case.prompt,
        "expected_regex": case.expected.pattern,
        "http_status": status,
        "content": content,
        "error": error_message,
        "semantically_valid": semantically_valid,
        "started": started,
        "finished": finished,
        "latency_ms": (finished - started) * 1000.0,
    }


def concurrency_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    events: list[tuple[float, int]] = []
    for sample in samples:
        events.append((float(sample["started"]), 1))
        events.append((float(sample["finished"]), -1))
    active = 0
    maximum = 0
    for _, delta in sorted(events, key=lambda item: (item[0], -item[1])):
        active += delta
        maximum = max(maximum, active)

    llama = [sample for sample in samples if sample["backend"] == "llama_cpp"]
    vllm = [sample for sample in samples if sample["backend"] == "vllm"]
    cross_backend_overlap = any(
        left["started"] < right["finished"] and right["started"] < left["finished"]
        for left in llama
        for right in vllm
    )
    return {
        "max_in_flight": maximum,
        "cross_backend_overlap": cross_backend_overlap,
    }


def backend_summary(samples: list[dict[str, Any]], backend: str) -> dict[str, Any]:
    selected = [sample for sample in samples if sample["backend"] == backend]
    latencies = [float(sample["latency_ms"]) for sample in selected]
    return {
        "requests": len(selected),
        "http_successes": sum(sample["error"] is None for sample in selected),
        "semantic_successes": sum(sample["semantically_valid"] for sample in selected),
        "p50_latency_ms": statistics.median(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
    }


def _values_by_device(
    metrics,
    name: str,
    labels: dict[str, str] | None = None,
    *,
    integral: bool,
    required: bool = True,
) -> dict[str, float | int]:
    selected: dict[str, float | int] = {}
    for sample in metrics.get(name, []):
        if labels and any(sample.labels.get(key) != value for key, value in labels.items()):
            continue
        device = sample.labels.get("device")
        if device is None or not device.isdigit() or str(int(device)) != device:
            raise ValueError(f"metric {name} has no canonical device label")
        if device in selected:
            raise ValueError(f"metric {name} repeats device {device}")
        if integral and not sample.value.is_integer():
            raise ValueError(f"metric {name} is not integral: {sample.value}")
        selected[device] = int(sample.value) if integral else float(sample.value)
    if not selected and required:
        available = [sample.labels for sample in metrics.get(name, [])[:10]]
        raise ValueError(
            f"metric {name} has no matching samples for labels {labels or {}}; "
            f"available={available}"
        )
    return selected


def _integral_by_device(
    metrics,
    name: str,
    labels: dict[str, str] | None = None,
    *,
    required: bool = True,
) -> dict[str, int]:
    return _values_by_device(
        metrics, name, labels, integral=True, required=required
    )  # type: ignore[return-value]


def _numeric_by_device(metrics, name: str) -> dict[str, float]:
    return _values_by_device(
        metrics, name, integral=False
    )  # type: ignore[return-value]


def primary_model_id(models: Any, model: str) -> int:
    if not isinstance(models, list):
        raise ValueError("model inventory was not a list")
    primary = [
        row
        for row in models
        if isinstance(row, dict)
        and row.get("name") == model
        and row.get("replica_id") == 0
    ]
    if len(primary) != 1:
        raise ValueError(f"expected one llama.cpp primary model row, found {primary!r}")
    model_id = primary[0].get("base_model_id")
    if isinstance(model_id, bool) or not isinstance(model_id, int) or model_id < 0:
        raise ValueError(f"llama.cpp primary has an invalid base_model_id: {model_id!r}")
    return model_id


def validate_mixed_memory(
    metrics_text: str, *, vllm_model: str, llama_model_id: int
) -> dict[str, Any]:
    metrics = parse_prometheus(metrics_text)
    vllm_labels = {"backend": "vllm", "model": vllm_model}
    backing = _integral_by_device(
        metrics, "kapsl_managed_backend_kv_backing_bytes", vllm_labels
    )
    quarantine = _integral_by_device(
        metrics, "kapsl_managed_backend_kv_quarantine_bytes", vllm_labels
    )
    # Runtime pool metrics retain the allocation class in the owner label.
    # Admission is established with the model-load representative while the
    # persistent shared KV allocation is charged to the same workload under
    # its exact class. Bind both samples to the selected primary replica so an
    # unrelated llama.cpp model cannot satisfy this gate.
    workload = f"{LLAMA_POOL_OWNER}:{llama_model_id}:0"
    admission_owner = f"{workload}:persistent-weights"
    kv_owner = f"{workload}:kv-cache"
    llama_admitted = _integral_by_device(
        metrics,
        "kapsl_gpu_device_pool_owner_admitted",
        {"owner": admission_owner},
    )
    llama_kv_admitted = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_owner_admitted", {"owner": kv_owner}
    )
    llama_usage = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_owner_usage_bytes", {"owner": kv_owner}
    )
    authority_available = _integral_by_device(
        metrics, "kapsl_device_memory_available_bytes"
    )
    pool_allocated = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_allocated_bytes"
    )
    pool_free = _integral_by_device(metrics, "kapsl_gpu_device_pool_free_bytes")
    pool_free_ranges = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_free_ranges"
    )
    largest_free_ranges = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_largest_free_range_bytes"
    )
    fragmentation = _numeric_by_device(
        metrics, "kapsl_gpu_device_pool_fragmentation_ratio"
    )
    if set(backing) != set(quarantine):
        raise ValueError(
            f"managed-vLLM backing/quarantine devices diverged: {backing} != {quarantine}"
        )
    if any(value <= 0 for value in backing.values()):
        raise ValueError(f"managed-vLLM backing is not active: {backing}")
    if any(quarantine.values()):
        raise ValueError(f"managed-vLLM has quarantined memory: {quarantine}")
    if (
        set(llama_admitted) != set(llama_usage)
        or set(llama_kv_admitted) != set(llama_usage)
        or any(value != 1 for value in llama_admitted.values())
        or any(value != 1 for value in llama_kv_admitted.values())
        or any(value <= 0 for value in llama_usage.values())
    ):
        raise ValueError(
            "llama.cpp shared-pool workload is not active: "
            f"admission_owner={admission_owner} admitted={llama_admitted} "
            f"kv_owner={kv_owner} kv_admitted={llama_kv_admitted} "
            f"usage={llama_usage}"
        )
    missing_authority = set(backing) - set(authority_available)
    if missing_authority or any(
        authority_available[device] <= 0 for device in backing
    ):
        raise ValueError(
            "mixed load consumed every authority byte instead of leaving ungranted VRAM: "
            f"{authority_available}"
        )
    owner_devices = set(llama_usage)
    if not owner_devices.issubset(backing):
        raise ValueError(
            "llama.cpp and managed vLLM are not active on the same devices: "
            f"llama={sorted(owner_devices)} vllm={sorted(backing)}"
        )
    pool_maps = (
        pool_allocated,
        pool_free,
        pool_free_ranges,
        largest_free_ranges,
        fragmentation,
    )
    if any(not owner_devices.issubset(values) for values in pool_maps) or any(
        pool_allocated[device] <= 0
        or pool_free[device] <= 0
        or pool_free_ranges[device] <= 0
        or largest_free_ranges[device] <= 0
        or largest_free_ranges[device] > pool_free[device]
        or not 0.0 <= fragmentation[device] <= 1.0
        for device in owner_devices
    ):
        raise ValueError(
            "mixed load did not retain a valid reusable general-pool range: "
            f"free={pool_free} ranges={pool_free_ranges} largest={largest_free_ranges} "
            f"fragmentation={fragmentation}"
        )
    return {
        "vllm_backing_bytes": backing,
        "vllm_quarantine_bytes": quarantine,
        "llama_admission_owner": admission_owner,
        "llama_kv_owner": kv_owner,
        "llama_owner_usage_bytes": llama_usage,
        "authority_available_bytes": authority_available,
        "general_pool_allocated_bytes": pool_allocated,
        "general_pool_free_bytes": pool_free,
        "general_pool_free_ranges": pool_free_ranges,
        "general_pool_largest_free_range_bytes": largest_free_ranges,
        "general_pool_fragmentation_ratio": fragmentation,
    }


def idle_pool_baseline(metrics_text: str, *, llama_model_id: int) -> dict[str, int]:
    """Pool allocated bytes per device with the model loaded and idle.

    Sampled after load and before any request. It holds the allocations that
    live as long as the model: the llama.cpp pack's shared-KV block table, and
    any weights the pool carries. Request KV must return to this baseline, not
    to zero.
    """
    metrics = parse_prometheus(metrics_text)
    workload = f"{LLAMA_POOL_OWNER}:{llama_model_id}:0"
    admitted = _integral_by_device(
        metrics,
        "kapsl_gpu_device_pool_owner_admitted",
        {"owner": f"{workload}:persistent-weights"},
    )
    idle_kv = _integral_by_device(
        metrics,
        "kapsl_gpu_device_pool_owner_usage_bytes",
        {"owner": f"{workload}:kv-cache"},
        required=False,
    )
    allocated = _integral_by_device(metrics, "kapsl_gpu_device_pool_allocated_bytes")
    if not admitted or any(value != 1 for value in admitted.values()):
        raise ValueError(
            f"llama.cpp workload is not admitted at idle: admitted={admitted}"
        )
    if any(value != 0 for value in idle_kv.values()):
        raise ValueError(f"llama.cpp holds request KV before any request: {idle_kv}")
    if not set(admitted).issubset(allocated):
        raise ValueError(
            f"pool allocated bytes are missing for devices {sorted(admitted)}: {allocated}"
        )
    return {device: allocated[device] for device in admitted}


def validate_released_mixed_memory(
    metrics_text: str,
    *,
    llama_model_id: int,
    active_devices: set[str],
    baseline_allocated: dict[str, int],
) -> dict[str, Any]:
    if not active_devices:
        raise ValueError("active llama.cpp KV devices were empty")
    if not active_devices.issubset(baseline_allocated):
        raise ValueError(
            f"no idle allocated-bytes baseline for devices {sorted(active_devices)}: "
            f"{baseline_allocated}"
        )
    metrics = parse_prometheus(metrics_text)
    workload = f"{LLAMA_POOL_OWNER}:{llama_model_id}:0"
    admission_owner = f"{workload}:persistent-weights"
    kv_owner = f"{workload}:kv-cache"
    admitted = _integral_by_device(
        metrics,
        "kapsl_gpu_device_pool_owner_admitted",
        {"owner": admission_owner},
    )
    residual_kv = _integral_by_device(
        metrics,
        "kapsl_gpu_device_pool_owner_usage_bytes",
        {"owner": kv_owner},
        required=False,
    )
    pool_allocated = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_allocated_bytes"
    )
    pool_free = _integral_by_device(metrics, "kapsl_gpu_device_pool_free_bytes")
    pool_free_ranges = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_free_ranges"
    )
    largest_free_ranges = _integral_by_device(
        metrics, "kapsl_gpu_device_pool_largest_free_range_bytes"
    )
    fragmentation = _numeric_by_device(
        metrics, "kapsl_gpu_device_pool_fragmentation_ratio"
    )
    if set(admitted) != active_devices or any(value != 1 for value in admitted.values()):
        raise ValueError(
            "llama.cpp workload admission changed after inference: "
            f"active_devices={sorted(active_devices)} admitted={admitted}"
        )
    if any(value != 0 for value in residual_kv.values()):
        raise ValueError(f"llama.cpp retained request KV after completion: {residual_kv}")
    pool_maps = (
        pool_allocated,
        pool_free,
        pool_free_ranges,
        largest_free_ranges,
        fragmentation,
    )
    if any(not active_devices.issubset(values) for values in pool_maps) or any(
        pool_allocated[device] != baseline_allocated[device]
        or pool_free[device] <= 0
        or pool_free_ranges[device] != 1
        or largest_free_ranges[device] != pool_free[device]
        or fragmentation[device] != 0.0
        for device in active_devices
    ):
        raise ValueError(
            "llama.cpp request KV did not return to its idle baseline in one fully reusable range: "
            f"allocated={pool_allocated} idle_baseline={baseline_allocated} "
            f"free={pool_free} ranges={pool_free_ranges} "
            f"largest={largest_free_ranges} fragmentation={fragmentation}"
        )
    return {
        "llama_residual_kv_bytes": residual_kv,
        "idle_baseline_allocated_bytes": baseline_allocated,
        "general_pool_allocated_bytes": pool_allocated,
        "general_pool_free_bytes": pool_free,
        "general_pool_free_ranges": pool_free_ranges,
        "general_pool_largest_free_range_bytes": largest_free_ranges,
        "general_pool_fragmentation_ratio": fragmentation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--metrics-url")
    parser.add_argument("--llama-model", required=True)
    parser.add_argument("--vllm-model", required=True)
    parser.add_argument("--requests-per-backend", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.requests_per_backend <= 0 or args.max_tokens <= 0:
        parser.error("request and token counts must be positive")

    llama_model_id = None
    idle_baseline: dict[str, int] | None = None
    memory_setup_error: Exception | None = None
    if args.metrics_url:
        try:
            with urllib.request.urlopen(
                f"{args.base_url.rstrip('/')}/api/models", timeout=args.timeout_seconds
            ) as response:
                llama_model_id = primary_model_id(json.load(response), args.llama_model)
            with urllib.request.urlopen(
                args.metrics_url, timeout=METRICS_REQUEST_TIMEOUT_SECONDS
            ) as response:
                idle_baseline = idle_pool_baseline(
                    response.read().decode("utf-8"), llama_model_id=llama_model_id
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            memory_setup_error = error

    work = []
    for backend, model in (
        ("llama_cpp", args.llama_model),
        ("vllm", args.vllm_model),
    ):
        for index in range(args.requests_per_backend):
            work.append((backend, model, CASES[index % len(CASES)]))

    barrier = threading.Barrier(len(work))
    active_memory = None
    last_active_memory_error: Exception | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(work)) as executor:
        futures = [
            executor.submit(
                request_once,
                args.base_url,
                backend,
                model,
                case,
                barrier,
                args.max_tokens,
                args.timeout_seconds,
            )
            for backend, model, case in work
        ]
        while (
            args.metrics_url
            and llama_model_id is not None
            and any(not future.done() for future in futures)
        ):
            try:
                with urllib.request.urlopen(
                    args.metrics_url, timeout=METRICS_REQUEST_TIMEOUT_SECONDS
                ) as response:
                    metrics_text = response.read().decode("utf-8")
                candidate = validate_mixed_memory(
                    metrics_text,
                    vllm_model=args.vllm_model,
                    llama_model_id=llama_model_id,
                )
                if active_memory is None or sum(
                    candidate["llama_owner_usage_bytes"].values()
                ) > sum(active_memory["llama_owner_usage_bytes"].values()):
                    active_memory = candidate
            except (OSError, ValueError, KeyError, TypeError) as error:
                last_active_memory_error = error
            time.sleep(METRICS_SAMPLE_INTERVAL_SECONDS)
        samples = [future.result(timeout=args.timeout_seconds + 30) for future in futures]

    concurrency = concurrency_summary(samples)
    summaries = {
        backend: backend_summary(samples, backend) for backend in ("llama_cpp", "vllm")
    }
    failures = []
    for backend, summary in summaries.items():
        if summary["http_successes"] != summary["requests"]:
            failures.append(f"{backend} had failed HTTP requests")
        if summary["semantic_successes"] != summary["requests"]:
            failures.append(f"{backend} returned semantically invalid answers")
    if concurrency["max_in_flight"] < 2:
        failures.append("requests did not overlap")
    if not concurrency["cross_backend_overlap"]:
        failures.append("llama.cpp and vLLM requests did not overlap")

    memory = None
    if args.metrics_url:
        if memory_setup_error is not None:
            failures.append(f"mixed memory accounting failed: {memory_setup_error}")
        elif llama_model_id is None:
            failures.append("mixed memory accounting failed: llama.cpp model ID is missing")
        elif idle_baseline is None:
            failures.append(
                "mixed memory accounting failed: no idle allocated-bytes baseline was sampled"
            )
        elif active_memory is None:
            failures.append(
                "mixed memory accounting failed: no in-flight shared-KV sample was observed; "
                f"last_error={last_active_memory_error}"
            )
        else:
            release = None
            last_release_error: Exception | None = None
            release_deadline = time.monotonic() + RELEASE_TIMEOUT_SECONDS
            while time.monotonic() < release_deadline:
                try:
                    with urllib.request.urlopen(
                        args.metrics_url, timeout=METRICS_REQUEST_TIMEOUT_SECONDS
                    ) as response:
                        metrics_text = response.read().decode("utf-8")
                    release = validate_released_mixed_memory(
                        metrics_text,
                        llama_model_id=llama_model_id,
                        active_devices=set(active_memory["llama_owner_usage_bytes"]),
                        baseline_allocated=idle_baseline,
                    )
                    break
                except (OSError, ValueError, KeyError, TypeError) as error:
                    last_release_error = error
                    time.sleep(METRICS_SAMPLE_INTERVAL_SECONDS)
            if release is None:
                failures.append(
                    "mixed memory accounting failed to observe request-KV release: "
                    f"{last_release_error}"
                )
            else:
                memory = {**active_memory, "post_completion": release}

    report = {
        "schema_version": 1,
        "status": "failed" if failures else "passed",
        "concurrency": concurrency,
        "backends": summaries,
        "memory": memory,
        "failures": failures,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
