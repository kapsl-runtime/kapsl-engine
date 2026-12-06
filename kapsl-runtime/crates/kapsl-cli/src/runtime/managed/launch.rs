//! Preparing a launch: the command line, the exact-memory launch plan and
//! the identifiers, ports and CUDA visibility a child gets.

use crate::runtime::managed::server::managed_kv_participant_config;
use crate::runtime::managed::{
    align_managed_vllm_elastic_plan, live_resize_keeps_async_scheduling, run_managed_vllm_planner,
    ManagedVllmDeployment, ManagedVllmLaunchSpec, ManagedVllmMemoryArgument, ManagedVllmProcess,
    EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL, MANAGED_VLLM_VMM_CONFORMANCE_ENV,
};
use kapsl_core::loader::Manifest;
use kapsl_engine_api::EngineError;
use sha2::{Digest, Sha256};
use std::net::TcpListener as StdTcpListener;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(super) fn reserve_loopback_port() -> Result<u16, String> {
    let listener = StdTcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("reserve managed vLLM loopback port: {error}"))?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| format!("resolve managed vLLM loopback port: {error}"))
}

pub(super) fn sanitize_identifier(value: &str) -> String {
    let sanitized = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '-'
            }
        })
        .collect::<String>();
    let sanitized = sanitized.trim_matches('-');
    if sanitized.is_empty() {
        "model".to_string()
    } else {
        sanitized.to_string()
    }
}

pub(super) fn child_cuda_visibility(device_ids: &[usize]) -> Result<String, String> {
    let inherited = std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty());
    match inherited {
        Some(physical_devices) => device_ids
            .iter()
            .map(|device_id| {
                physical_devices.get(*device_id).cloned().ok_or_else(|| {
                    format!(
                        "selected CUDA device {} is outside inherited CUDA_VISIBLE_DEVICES={}",
                        device_id,
                        physical_devices.join(",")
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|values| values.join(",")),
        None => Ok(device_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")),
    }
}

pub(super) fn model_fingerprint(manifest: &Manifest, model_root: &Path) -> Result<String, String> {
    let mut hasher = Sha256::new();
    let manifest = serde_json::to_vec(manifest)
        .map_err(|error| format!("serialize model manifest for fingerprint: {error}"))?;
    hasher.update(&manifest);
    let entries = std::fs::read_dir(model_root)
        .map_err(|error| format!("read model directory {}: {error}", model_root.display()))?;
    let mut assets = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            format!(
                "read an entry in model directory {}: {error}",
                model_root.display()
            )
        })?;
        let metadata = entry
            .metadata()
            .map_err(|error| format!("stat model asset {}: {error}", entry.path().display()))?;
        if metadata.is_file() {
            assets.push((
                entry.file_name().to_string_lossy().into_owned(),
                metadata.len(),
            ));
        }
    }
    assets.sort();
    for (name, bytes) in assets {
        hasher.update(name.as_bytes());
        hasher.update([0]);
        hasher.update(bytes.to_le_bytes());
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_kv_transfer_config(
    control_endpoint: &str,
    participant_id: &str,
    model_fingerprint: &str,
    device_ids: &[usize],
    lease_ttl_ms: u64,
    provisioning_grant: Option<&kapsl_kv_abi::KvProvisioningGrant>,
    live_resize: bool,
    vmm_conformance: bool,
) -> Result<String, String> {
    if vmm_conformance && !live_resize {
        return Err("managed vLLM VMM conformance requires live resize".to_string());
    }
    // The connector reads the same participant configuration document every
    // adapter does; vLLM carries it as the connector's extra config.
    let mut extra = managed_kv_participant_config(
        control_endpoint,
        participant_id,
        model_fingerprint,
        kapsl_kv_abi::KvParticipantMode::SharedPool,
        device_ids,
        lease_ttl_ms,
    )?;
    extra.live_resize = live_resize;
    extra.vmm_conformance = vmm_conformance;
    extra.provisioning_grant = provisioning_grant.cloned();
    extra
        .validate()
        .map_err(|error| format!("managed vLLM participant config: {error}"))?;
    let extra = serde_json::to_value(&extra)
        .map_err(|error| format!("serialize managed vLLM participant config: {error}"))?;
    serde_json::to_string(&serde_json::json!({
        "kv_connector": "KapslConnectorV1",
        "kv_role": "kv_both",
        "kv_connector_module_path": "kapsl_vllm_connector",
        "kv_connector_extra_config": extra,
    }))
    .map_err(|error| format!("serialize managed vLLM KV transfer config: {error}"))
}

impl ManagedVllmProcess {
    pub(super) fn build_command(&self) -> Result<Command, EngineError> {
        let launch = self.launch.lock().clone();
        if launch.kv_transfer_config.trim().is_empty() {
            return Err(EngineError::backend(
                "managed vLLM launch has no provisioned KV transfer configuration".to_string(),
            ));
        }
        let mut command = Command::new(&self.spec.python);
        command
            .arg("-m")
            .arg("vllm.entrypoints.openai.api_server")
            .arg("--model")
            .arg(&self.spec.model_root)
            .args(["--served-model-name", &self.spec.served_model_name])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &self.spec.port.to_string()])
            .args(["--attention-backend", "FLASH_ATTN"])
            .args([
                "--max-model-len",
                &self.spec.settings.max_model_len.to_string(),
            ])
            .arg("--enable-prefix-caching")
            .args(["--kv-transfer-config", &launch.kv_transfer_config])
            .env("CUDA_VISIBLE_DEVICES", &self.spec.cuda_visible_devices)
            .env("VLLM_WORKER_MULTIPROC_METHOD", "spawn");
        match launch.memory_argument {
            ManagedVllmMemoryArgument::LegacyFraction(utilization) => {
                command.args(["--gpu-memory-utilization", &utilization.to_string()]);
            }
            ManagedVllmMemoryArgument::ExactBytes(bytes) => {
                if bytes == 0 {
                    return Err(EngineError::backend(
                        "managed vLLM exact launch has a zero-byte KV grant".to_string(),
                    ));
                }
                command
                    .args(["--kv-cache-memory-bytes", &bytes.to_string()])
                    .args([
                        "--gpu-memory-utilization",
                        EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL,
                    ]);
            }
        }
        if self.spec.settings.enforce_eager {
            command.arg("--enforce-eager");
        }
        if self.spec.settings.live_resize.is_some()
            && !live_resize_keeps_async_scheduling(
                self.spec.settings.live_resize.as_ref(),
                self.spec.connector_capabilities,
            )
        {
            // Pinned vLLM overlaps two model batches by default. A KV tail
            // may be unmapped only when no batch scheduled earlier can still
            // write it. A connector that does not declare that it waits for
            // those batches is safe only with one batch in flight.
            command.arg("--no-async-scheduling");
        }
        if self.spec.tensor_parallel_size > 1 {
            command.args([
                "--tensor-parallel-size",
                &self.spec.tensor_parallel_size.to_string(),
            ]);
        }
        if let Some(bin_dir) = self
            .spec
            .python
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            let mut paths = vec![bin_dir.to_path_buf()];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            let path = std::env::join_paths(paths).map_err(|error| {
                EngineError::backend(format!("build managed vLLM PATH: {error}"))
            })?;
            command.env("PATH", path);
        }
        #[cfg(unix)]
        command.process_group(0);
        Ok(command)
    }

    pub(super) fn install_exact_launch(
        &self,
        kv_transfer_config: String,
        bytes: u64,
        initial_kv_blocks: u64,
    ) {
        *self.launch.lock() = ManagedVllmLaunchSpec {
            kv_transfer_config,
            memory_argument: ManagedVllmMemoryArgument::ExactBytes(bytes),
        };
        self.initial_kv_blocks
            .store(initial_kv_blocks, Ordering::Release);
    }

    pub(super) async fn prepare_exact_launch(
        &self,
        deployment: &Arc<ManagedVllmDeployment>,
        participant_base: &str,
    ) -> Result<(), EngineError> {
        let Some(invocation) = self.spec.planner_invocation.clone() else {
            return Ok(());
        };
        let _preparation = self.launch_preparation.lock().await;
        if self.shutdown.load(Ordering::Acquire) {
            return Err(EngineError::backend(
                "managed vLLM was shut down before exact KV preparation".to_string(),
            ));
        }
        let coordinator = deployment.coordinator().map_err(EngineError::backend)?;
        let cached_template = { self.exact_plan.lock().clone() };
        let template = if let Some(template) = cached_template {
            template
        } else {
            let python = self.spec.python.clone();
            let invocation_for_task = invocation.clone();
            let planned = tokio::task::spawn_blocking(move || {
                run_managed_vllm_planner(&python, &invocation_for_task)
            })
            .await
            .map_err(|error| {
                EngineError::backend(format!(
                    "managed vLLM planner task failed before completion: {error}"
                ))
            })
            .and_then(|result| result.map_err(EngineError::from));
            let mut template = match planned {
                Ok(template) => template,
                Err(error) => {
                    if let Some(telemetry) = &self.telemetry {
                        telemetry.planning_rejected("planner");
                    }
                    return Err(error);
                }
            };
            if template.live_resize {
                let alignment_coordinator = coordinator.clone();
                let domains = template.grant_request.memory_domains.clone();
                let bytes_per_block = template
                    .grant_request
                    .candidates
                    .first()
                    .map(|candidate| candidate.bytes_per_block)
                    .ok_or_else(|| {
                        EngineError::backend(
                            "managed vLLM elastic planner returned no grant candidates",
                        )
                    })?;
                let alignment = tokio::task::spawn_blocking(move || {
                    alignment_coordinator
                        .managed_vllm_live_resize_alignment_blocks(&domains, bytes_per_block)
                })
                .await
                .map_err(|error| {
                    EngineError::backend(format!(
                        "managed vLLM CUDA VMM alignment task failed: {error}"
                    ))
                })?
                .map_err(EngineError::backend)?;
                align_managed_vllm_elastic_plan(&mut template, alignment)
                    .map_err(EngineError::backend)?;
            }
            *self.exact_plan.lock() = Some(template.clone());
            template
        };
        let grant_request = template.grant_request.clone();
        let grant_coordinator = coordinator.clone();
        let grant = tokio::task::spawn_blocking(move || {
            grant_coordinator.reserve_provisional_kv_grant(&grant_request)
        })
        .await
        .map_err(|error| {
            EngineError::backend(format!(
                "managed vLLM KV grant task failed before completion: {error}"
            ))
        })
        .and_then(|result| {
            result.map_err(|error| EngineError::backend(format!("managed vLLM KV grant: {error}")))
        });
        let grant = match grant {
            Ok(grant) => grant,
            Err(error) => {
                if let Some(telemetry) = &self.telemetry {
                    telemetry.planning_rejected("authority");
                }
                return Err(error);
            }
        };
        if let Some(telemetry) = &self.telemetry {
            telemetry.observe_grant(&template, &grant);
        }
        let granted_bytes = match grant
            .selected_candidate
            .block_count
            .checked_mul(grant.selected_candidate.bytes_per_block)
        {
            Some(bytes) => bytes,
            None => {
                coordinator.cancel_provisional_kv_grants(participant_base);
                return Err(EngineError::backend(
                    "managed vLLM KV grant bytes overflowed",
                ));
            }
        };
        let config = match build_kv_transfer_config(
            &deployment.control_endpoint,
            participant_base,
            &invocation.model_fingerprint,
            &invocation.device_ids,
            deployment.lease_ttl_ms,
            Some(&grant.proof),
            template.live_resize,
            template.live_resize
                && matches!(
                    std::env::var(MANAGED_VLLM_VMM_CONFORMANCE_ENV),
                    Ok(value) if value == "1"
                ),
        ) {
            Ok(config) => config,
            Err(error) => {
                coordinator.cancel_provisional_kv_grants(participant_base);
                return Err(EngineError::backend(error));
            }
        };
        let launch_bytes = if template.live_resize {
            template.maximum_bytes_per_rank
        } else {
            granted_bytes
        };
        self.install_exact_launch(config, launch_bytes, grant.selected_candidate.block_count);
        let available = grant
            .authority_snapshot
            .domains
            .iter()
            .filter_map(|domain| {
                invocation.device_ids.iter().find_map(|device_id| {
                    (domain.domain
                        == crate::runtime::memory::MemoryDomain::Cuda {
                            device_id: *device_id,
                        })
                    .then_some(format!("{}:{}", device_id, domain.available_bytes))
                })
            })
            .collect::<Vec<_>>()
            .join(",");
        log::info!(
            "[vllm-memory] grant model={} desired_per_rank={} granted_per_rank={} virtual_maximum_per_rank={} minimum_per_rank={} target_concurrency={} effective_concurrency={} candidate={} generation={} live_resize={} authority_available=[{}]",
            invocation.model_fingerprint,
            template.requested_bytes_per_rank,
            granted_bytes,
            template.maximum_bytes_per_rank,
            template.minimum_bytes_per_rank,
            template.target_concurrency,
            grant.selected_candidate.effective_target_concurrency,
            grant.selected_candidate_index,
            grant.proof.authority_generation,
            template.live_resize,
            available,
        );
        Ok(())
    }
}
