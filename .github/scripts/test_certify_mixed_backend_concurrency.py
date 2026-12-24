#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
MODULE_PATH = SCRIPT_DIR / "certify-mixed-backend-concurrency.py"
SPEC = importlib.util.spec_from_file_location("certify_mixed_backend_concurrency", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


class MixedBackendMemoryTests(unittest.TestCase):
    def fixture(self, available: int = 1024, quarantine: int = 0) -> str:
        return "\n".join(
            [
                'kapsl_managed_backend_kv_backing_bytes{backend="vllm",model="vllm",replica="0",device="0"} 600',
                f'kapsl_managed_backend_kv_quarantine_bytes{{backend="vllm",model="vllm",replica="0",device="0"}} {quarantine}',
                'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:7:0:persistent-weights"} 1',
                'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:7:0:kv-cache"} 1',
                'kapsl_gpu_device_pool_owner_usage_bytes{device="0",owner="llama-cpp:7:0:kv-cache"} 256',
                f'kapsl_device_memory_available_bytes{{device="0"}} {available}',
                'kapsl_gpu_device_pool_allocated_bytes{device="0"} 512',
                'kapsl_gpu_device_pool_free_bytes{device="0"} 512',
                'kapsl_gpu_device_pool_free_ranges{device="0"} 1',
                'kapsl_gpu_device_pool_largest_free_range_bytes{device="0"} 512',
                'kapsl_gpu_device_pool_fragmentation_ratio{device="0"} 0',
            ]
        )

    def released_fixture(self, residual_kv: int | None = None) -> str:
        rows = [
            'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:7:0:persistent-weights"} 1',
            'kapsl_gpu_device_pool_allocated_bytes{device="0"} 0',
            'kapsl_gpu_device_pool_free_bytes{device="0"} 1024',
            'kapsl_gpu_device_pool_free_ranges{device="0"} 1',
            'kapsl_gpu_device_pool_largest_free_range_bytes{device="0"} 1024',
            'kapsl_gpu_device_pool_fragmentation_ratio{device="0"} 0',
        ]
        if residual_kv is not None:
            rows.append(
                'kapsl_gpu_device_pool_owner_usage_bytes{device="0",owner="llama-cpp:7:0:kv-cache"} '
                f"{residual_kv}"
            )
        return "\n".join(rows)

    def test_mixed_memory_requires_both_owners_and_ungranted_headroom(self):
        result = probe.validate_mixed_memory(
            self.fixture(), vllm_model="vllm", llama_model_id=7
        )
        self.assertEqual(
            result["llama_admission_owner"], "llama-cpp:7:0:persistent-weights"
        )
        self.assertEqual(result["llama_kv_owner"], "llama-cpp:7:0:kv-cache")
        self.assertEqual(result["authority_available_bytes"], {"0": 1024})

    def test_unrelated_or_legacy_owner_cannot_satisfy_gate(self):
        # Another model's admission, and the KV label of 0.3.2's built-in
        # llama.cpp route, do not count for the pack under test.
        metrics = self.fixture().replace(
            'owner="llama-cpp:7:0:persistent-weights"',
            'owner="llama-cpp:8:0:persistent-weights"',
        ).replace('owner="llama-cpp:7:0:kv-cache"', 'owner="gguf:7:0:kv-cache"')
        with self.assertRaisesRegex(ValueError, "has no matching samples"):
            probe.validate_mixed_memory(
                metrics, vllm_model="vllm", llama_model_id=7
            )

    def test_completed_request_kv_may_disappear_but_pool_must_fully_coalesce(self):
        released = probe.validate_released_mixed_memory(
            self.released_fixture(),
            llama_model_id=7,
            active_devices={"0"},
            baseline_allocated={"0": 0},
        )
        self.assertEqual(released["llama_residual_kv_bytes"], {})
        self.assertEqual(released["general_pool_allocated_bytes"], {"0": 0})
        with self.assertRaisesRegex(ValueError, "retained request KV"):
            probe.validate_released_mixed_memory(
                self.released_fixture(residual_kv=1),
                llama_model_id=7,
                active_devices={"0"},
                baseline_allocated={"0": 0},
            )

    def test_released_pool_rejects_fragmentation_or_a_live_range(self):
        fragmented = self.released_fixture().replace(
            'kapsl_gpu_device_pool_allocated_bytes{device="0"} 0',
            'kapsl_gpu_device_pool_allocated_bytes{device="0"} 1',
        ).replace(
            'kapsl_gpu_device_pool_largest_free_range_bytes{device="0"} 1024',
            'kapsl_gpu_device_pool_largest_free_range_bytes{device="0"} 1023',
        )
        with self.assertRaisesRegex(ValueError, "fully reusable range"):
            probe.validate_released_mixed_memory(
                fragmented,
                llama_model_id=7,
                active_devices={"0"},
                baseline_allocated={"0": 0},
            )

    # Numbers from the v0.3.0 qualification run: `metrics-initial.txt` (idle, model
    # loaded, no request yet) shows the llama.cpp pack's shared-KV block table,
    # then labelled `gguf:1:0:block-table`, at 49152 bytes, persistent weights
    # external (0),
    # and no kv-cache owner. The mixed run's post-release sample was
    # allocated=49152 free=1669283840 ranges=1 largest=1669283840 fragmentation=0.
    BLOCK_TABLE_BYTES = 49152

    def idle_fixture(self, kv_usage: int | None = None) -> str:
        rows = [
            'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:1:0:block-table"} 1',
            'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:1:0:persistent-weights"} 1',
            'kapsl_gpu_device_pool_owner_usage_bytes{device="0",owner="llama-cpp:1:0:block-table"} 49152',
            'kapsl_gpu_device_pool_owner_usage_bytes{device="0",owner="llama-cpp:1:0:persistent-weights"} 0',
            'kapsl_gpu_device_pool_allocated_bytes{device="0"} 49152',
        ]
        if kv_usage is not None:
            rows.append(
                'kapsl_gpu_device_pool_owner_usage_bytes{device="0",owner="llama-cpp:1:0:kv-cache"} '
                f"{kv_usage}"
            )
        return "\n".join(rows)

    def released_with_block_table(self, allocated: int = 49152) -> str:
        return "\n".join(
            [
                'kapsl_gpu_device_pool_owner_admitted{device="0",owner="llama-cpp:1:0:persistent-weights"} 1',
                f'kapsl_gpu_device_pool_allocated_bytes{{device="0"}} {allocated}',
                'kapsl_gpu_device_pool_free_bytes{device="0"} 1669283840',
                'kapsl_gpu_device_pool_free_ranges{device="0"} 1',
                'kapsl_gpu_device_pool_largest_free_range_bytes{device="0"} 1669283840',
                'kapsl_gpu_device_pool_fragmentation_ratio{device="0"} 0',
            ]
        )

    def test_idle_baseline_keeps_the_persistent_block_table(self):
        baseline = probe.idle_pool_baseline(self.idle_fixture(), llama_model_id=1)
        self.assertEqual(baseline, {"0": self.BLOCK_TABLE_BYTES})

    def test_idle_baseline_rejects_request_kv_before_any_request_or_an_unknown_model(self):
        with self.assertRaisesRegex(ValueError, "before any request"):
            probe.idle_pool_baseline(self.idle_fixture(kv_usage=4096), llama_model_id=1)
        with self.assertRaisesRegex(ValueError, "no matching samples"):
            probe.idle_pool_baseline(self.idle_fixture(), llama_model_id=2)

    def test_request_kv_returning_to_the_idle_baseline_passes_where_zero_failed(self):
        baseline = probe.idle_pool_baseline(self.idle_fixture(), llama_model_id=1)
        released = probe.validate_released_mixed_memory(
            self.released_with_block_table(),
            llama_model_id=1,
            active_devices={"0"},
            baseline_allocated=baseline,
        )
        self.assertEqual(released["general_pool_allocated_bytes"], {"0": 49152})
        self.assertEqual(released["idle_baseline_allocated_bytes"], {"0": 49152})
        # The old zero baseline rejects the same sample, as it did on the box.
        with self.assertRaisesRegex(ValueError, "idle baseline"):
            probe.validate_released_mixed_memory(
                self.released_with_block_table(),
                llama_model_id=1,
                active_devices={"0"},
                baseline_allocated={"0": 0},
            )

    def test_bytes_above_the_idle_baseline_after_release_still_fail(self):
        with self.assertRaisesRegex(ValueError, "idle baseline"):
            probe.validate_released_mixed_memory(
                self.released_with_block_table(allocated=49152 + 4096),
                llama_model_id=1,
                active_devices={"0"},
                baseline_allocated={"0": self.BLOCK_TABLE_BYTES},
            )
        with self.assertRaisesRegex(ValueError, "no idle allocated-bytes baseline"):
            probe.validate_released_mixed_memory(
                self.released_with_block_table(),
                llama_model_id=1,
                active_devices={"0"},
                baseline_allocated={},
            )

    def test_primary_model_id_is_strict_and_unambiguous(self):
        self.assertEqual(
            probe.primary_model_id(
                [{"name": "llama", "replica_id": 0, "base_model_id": 7}],
                "llama",
            ),
            7,
        )
        with self.assertRaisesRegex(ValueError, "invalid base_model_id"):
            probe.primary_model_id(
                [{"name": "llama", "replica_id": 0, "base_model_id": True}],
                "llama",
            )

    def test_llama_and_vllm_must_share_a_device(self):
        metrics = self.fixture().replace(
            'kapsl_managed_backend_kv_backing_bytes{backend="vllm",model="vllm",replica="0",device="0"}',
            'kapsl_managed_backend_kv_backing_bytes{backend="vllm",model="vllm",replica="0",device="1"}',
        ).replace(
            'kapsl_managed_backend_kv_quarantine_bytes{backend="vllm",model="vllm",replica="0",device="0"}',
            'kapsl_managed_backend_kv_quarantine_bytes{backend="vllm",model="vllm",replica="0",device="1"}',
        ).replace(
            'kapsl_device_memory_available_bytes{device="0"}',
            'kapsl_device_memory_available_bytes{device="1"}',
        )
        with self.assertRaisesRegex(ValueError, "same devices"):
            probe.validate_mixed_memory(
                metrics, vllm_model="vllm", llama_model_id=7
            )

    def test_pool_metrics_are_joined_by_device_instead_of_exposition_order(self):
        metrics = self.fixture() + "\n" + "\n".join(
            [
                'kapsl_managed_backend_kv_backing_bytes{backend="vllm",model="vllm",replica="0",device="1"} 700',
                'kapsl_managed_backend_kv_quarantine_bytes{backend="vllm",model="vllm",replica="0",device="1"} 0',
                'kapsl_device_memory_available_bytes{device="1"} 2048',
                'kapsl_gpu_device_pool_allocated_bytes{device="1"} 0',
                'kapsl_gpu_device_pool_free_bytes{device="1"} 1',
                'kapsl_gpu_device_pool_free_ranges{device="1"} 1',
                'kapsl_gpu_device_pool_largest_free_range_bytes{device="1"} 1',
                'kapsl_gpu_device_pool_fragmentation_ratio{device="1"} 0',
            ]
        )
        result = probe.validate_mixed_memory(
            metrics, vllm_model="vllm", llama_model_id=7
        )
        self.assertEqual(result["vllm_backing_bytes"], {"0": 600, "1": 700})
        self.assertEqual(result["general_pool_allocated_bytes"]["0"], 512)

    def test_zero_available_or_quarantine_fails(self):
        with self.assertRaisesRegex(ValueError, "ungranted"):
            probe.validate_mixed_memory(
                self.fixture(available=0), vllm_model="vllm", llama_model_id=7
            )
        with self.assertRaisesRegex(ValueError, "quarantined"):
            probe.validate_mixed_memory(
                self.fixture(quarantine=1), vllm_model="vllm", llama_model_id=7
            )


if __name__ == "__main__":
    unittest.main()
