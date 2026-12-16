use super::*;
use crate::manager::tests::{sign_artifact, sign_index};
use crate::manager::{
    current_platform, sha256_file, BackendExecutionMode, BackendPayloadManifest,
    MANAGED_ADAPTER_ABI, PAYLOAD_MANIFEST_NAME, STANDARD_NATIVE_ADAPTER_ABI,
};
use ed25519_dalek::SigningKey;
use flate2::write::GzEncoder;
use flate2::Compression;
use kapsl_core::ModelContract;
use kapsl_engine_core::runtime::model::{
    BackendAccelerator, BackendRequest, BackendSelector, BackendSource, BackendTarget,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::path::Path;

pub(crate) const RUNTIME: &str = "0.3.3";
const ENTRYPOINT: &[u8] = b"#!/bin/sh\nexit 0\n";
const LICENSE: &[u8] = b"license text\n";

/// A pack archive: `payload`, an executable at its entrypoint and a license.
fn write_archive(path: &Path, payload: &BackendPayloadManifest) {
    let gzip = GzEncoder::new(File::create(path).unwrap(), Compression::fast());
    let mut builder = tar::Builder::new(gzip);
    let manifest = serde_json::to_vec_pretty(payload).unwrap();
    for (name, bytes, mode) in [
        (PAYLOAD_MANIFEST_NAME, manifest.as_slice(), 0o644),
        (payload.entrypoint.as_str(), ENTRYPOINT, 0o755),
        ("LICENSE", LICENSE, 0o644),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(mode);
        header.set_cksum();
        builder.append_data(&mut header, name, bytes).unwrap();
    }
    builder.into_inner().unwrap().finish().unwrap();
}

/// The signed index entry of a backend contract v1 pack whose archive is in
/// `root`: a managed CUDA pack, or a native CPU pack.
pub(crate) fn contract_pack(
    root: &Path,
    signing: &SigningKey,
    backend: &str,
    managed: bool,
) -> Value {
    if managed {
        contract_build(root, signing, backend, "cu130", "cuda", true)
    } else {
        contract_build(root, signing, backend, "cpu", "cpu", false)
    }
}

/// The signed index entry of the build `profile` of `backend` for
/// `accelerator`: a backend contract v1 pack, managed or native, whose
/// archive is in `root`.
pub(crate) fn contract_build(
    root: &Path,
    signing: &SigningKey,
    backend: &str,
    profile: &str,
    accelerator: &str,
    managed: bool,
) -> Value {
    let (entrypoint, adapter_abi, mode) = if managed {
        (
            "bin/adapter",
            MANAGED_ADAPTER_ABI,
            BackendExecutionMode::Managed,
        )
    } else {
        (
            "lib/libadapter.so",
            STANDARD_NATIVE_ADAPTER_ABI,
            BackendExecutionMode::Native,
        )
    };
    let kv_mode = (!managed).then(|| "shared_pool".to_string());
    let artifact = root.join(format!("{backend}-{profile}.tar.gz"));
    write_archive(
        &artifact,
        &BackendPayloadManifest {
            schema_version: 1,
            backend: backend.to_string(),
            profile: profile.to_string(),
            pack_version: "1.2.0".to_string(),
            runtime_abi: 1,
            adapter_abi: Some(adapter_abi.to_string()),
            platform: current_platform(),
            execution_mode: mode,
            kv_mode: kv_mode.clone(),
            entrypoint: entrypoint.to_string(),
        },
    );
    let digest = sha256_file(&artifact).unwrap();
    let sha256 = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let mut pack = json!({
        "schema_version": 1,
        "backend": backend,
        "aliases": [format!("{backend}.alias")],
        "profile": profile,
        "pack_version": "1.2.0",
        "runtime_abi": 1,
        "adapter_abi": adapter_abi,
        "compatible_kapsl": format!("={RUNTIME}"),
        "platform": current_platform(),
        "architecture": std::env::consts::ARCH,
        "accelerator_profile": accelerator,
        "accelerator_requirements": { "kind": accelerator },
        "execution_mode": mode.as_str(),
        "formats": ["safetensors"],
        "model_types": ["causal-lm"],
        "tasks": ["generate"],
        "capabilities": {
            "batching": true,
            "streaming": true,
            "cancellation": true,
            "memory_reporting": true,
            "governed_device_allocator": false,
            "scoped_device_allocator": false,
            "kv_participation": true,
            "concurrent_inference": true
        },
        "memory_behavior": {
            "planned_reporting": true,
            "live_reporting": true,
            "request_reporting": true,
            "synchronize_before_free": false
        },
        "limits": { "tensor_parallel": 8 },
        "settings_schema": { "type": "object", "additionalProperties": false },
        "priority": if managed { 50 } else { 10 },
        "entrypoint": entrypoint,
        "installed_bytes": 4096,
        "files": { (entrypoint): sha256(ENTRYPOINT), "LICENSE": sha256(LICENSE) },
        "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }],
        // A URL separates with `/`, also for a Windows path.
        "artifact": format!("file://{}", artifact.display()).replace('\\', "/"),
        "download_bytes": fs::metadata(&artifact).unwrap().len(),
        "sha256": digest,
        "signature": sign_artifact(signing, &digest)
    });
    if accelerator != "cpu" {
        pack["minimum_cuda"] = json!("12.0");
    }
    if managed {
        pack["capabilities"]["openai_wire"] = json!(true);
    } else {
        pack["kv_mode"] = json!(kv_mode);
        pack["accelerator_requirements"]["execution_providers"] = json!([accelerator]);
        pack["accelerator_requirements"]["implicit_cpu_fallback"] = json!(false);
        pack["memory_behavior"]["device_allocation"] = json!(if accelerator == "cpu" {
            "host"
        } else {
            "governed"
        });
        // A native pack for an accelerator allocates from the device pool.
        pack["capabilities"]["governed_device_allocator"] = json!(accelerator != "cpu");
    }
    pack
}

/// An index entry from before the contract: a server pack that the engine's
/// own backend code launches.
fn earlier_pack(signing: &SigningKey) -> Value {
    let digest = "a".repeat(64);
    json!({
        "schema_version": 1,
        "backend": "vllm",
        "profile": "cu130-flash-attn",
        "pack_version": "0.26.1",
        "runtime_abi": 1,
        "compatible_kapsl": format!("={RUNTIME}"),
        "platform": current_platform(),
        "architecture": std::env::consts::ARCH,
        "accelerator_profile": "cuda",
        "minimum_cuda": "12.0",
        "execution_mode": "external",
        "entrypoint": "bin/python",
        "artifact": "https://downloads.example.invalid/vllm.tar.gz",
        "download_bytes": 10,
        "installed_bytes": 4096,
        "sha256": digest,
        "signature": sign_artifact(signing, &digest),
        "files": { "bin/python": "b".repeat(64) },
        "priority": 1
    })
}

pub(crate) fn signing_key() -> SigningKey {
    SigningKey::from_bytes(&[7_u8; 32])
}

/// A catalog over a signed index of `packs`. The directory holds the index,
/// the archives and the pack cache.
fn catalog_of(
    packs: impl FnOnce(&Path, &SigningKey) -> Vec<Value>,
    offline: bool,
) -> (tempfile::TempDir, SignedPackCatalog) {
    let root = tempfile::tempdir().unwrap();
    let signing = signing_key();
    let packs = packs(root.path(), &signing);
    let manager = manager_of(root.path(), RUNTIME, packs, &signing, offline);
    (root, SignedPackCatalog::new(manager))
}

/// A manager for Kapsl `runtime` over a signed index of `packs`. The index
/// and the pack cache are in `root`.
pub(crate) fn manager_of(
    root: &Path,
    runtime: &str,
    packs: Vec<Value>,
    signing: &SigningKey,
    offline: bool,
) -> BackendManager {
    let index = json!({
        "schema_version": 1,
        "runtime_version": runtime,
        "generated_at": "2026-12-13T00:00:00Z",
        "packs": packs
    });
    let index_path = root.join("backend-index.json");
    let bytes = serde_json::to_vec_pretty(&index).unwrap();
    fs::write(&index_path, &bytes).unwrap();
    fs::write(
        format!("{}.sig", index_path.display()),
        sign_index(signing, &bytes),
    )
    .unwrap();
    BackendManager::for_test(
        root.join("cache"),
        runtime,
        index_path,
        signing.verifying_key(),
        offline,
    )
}

fn three_packs(root: &Path, signing: &SigningKey) -> Vec<Value> {
    vec![
        contract_pack(root, signing, "example-managed", true),
        earlier_pack(signing),
        contract_pack(root, signing, "example-native", false),
    ]
}

fn cuda_host() -> BackendTarget {
    BackendTarget {
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator: BackendAccelerator::Cuda,
        cuda_version: Some("13.0".to_string()),
        driver_version: Some("580.1".to_string()),
    }
}

/// The pack `auto` selects on a CUDA host for a SafeTensors causal LM.
fn selected(packs: &[PackManifest]) -> PackSelection {
    let contract = ModelContract {
        format: "safetensors".to_string(),
        model_type: "causal-lm".to_string(),
        task: "generate".to_string(),
    };
    BackendSelector::new(cuda_host(), RUNTIME)
        .unwrap()
        .select(packs, &contract, &BackendRequest::Auto, BackendSource::Auto)
        .unwrap()
        .selected
}

#[test]
fn the_catalog_lists_the_contract_packs_of_the_signed_index() {
    let (_root, catalog) = catalog_of(three_packs, false);
    let packs = catalog.candidates().unwrap();
    let backends: Vec<&str> = packs.iter().map(|pack| pack.backend.as_str()).collect();
    assert_eq!(backends, ["example-managed", "example-native"]);

    // The manifests keep what the manager's own index types do not read.
    let managed = &packs[0];
    assert_eq!(managed.aliases, ["example-managed.alias"]);
    assert_eq!(
        managed
            .limits
            .unwrap()
            .tensor_parallel
            .map(|ranks| ranks.get()),
        Some(8)
    );
    assert_eq!(
        managed.settings_schema.as_ref().unwrap()["additionalProperties"],
        json!(false)
    );
    assert!(managed.capabilities.openai_wire);
    assert_eq!(
        packs[1].kv_mode,
        Some(kapsl_pack_manifest::KvMode::SharedPool)
    );
}

#[test]
fn an_entry_that_is_not_a_contract_pack_is_left_out_with_the_reason() {
    let root = tempfile::tempdir().unwrap();
    let signing = signing_key();
    let mut breaks_a_rule = contract_pack(root.path(), &signing, "half-done", true);
    breaks_a_rule["capabilities"]["cancellation"] = json!(false);
    let mut unknown_field = contract_pack(root.path(), &signing, "extra", true);
    unknown_field["future_field"] = json!(1);
    let index = json!({
        "packs": [
            contract_pack(root.path(), &signing, "example-managed", true),
            earlier_pack(&signing),
            breaks_a_rule,
            unknown_field
        ]
    });

    let (contract, other) = contract_entries(&serde_json::to_vec(&index).unwrap()).unwrap();
    assert_eq!(contract.len(), 1);
    assert_eq!(contract[0].manifest.backend, "example-managed");
    assert!(contract[0].artifact.starts_with("file://"));

    let reasons: Vec<(&str, &str)> = other
        .iter()
        .map(|entry| (entry.identity.as_str(), entry.reason.as_str()))
        .collect();
    assert_eq!(reasons.len(), 3, "{reasons:?}");
    assert_eq!(reasons[0].0, "vllm/cu130-flash-attn");
    assert!(reasons[0].1.contains("external"), "{reasons:?}");
    assert_eq!(reasons[1].0, "half-done/cu130");
    assert!(
        reasons[1]
            .1
            .contains("a streaming pack must support cancellation"),
        "{reasons:?}"
    );
    assert_eq!(reasons[2].0, "extra/cu130");
    assert!(reasons[2].1.contains("future_field"), "{reasons:?}");

    assert!(contract_entries(b"{}").is_err());
    assert!(contract_entries(b"not json").is_err());
}

#[test]
fn ensure_installs_the_selected_pack_from_its_signed_entry() {
    let (_root, catalog) = catalog_of(three_packs, false);
    let packs = catalog.candidates().unwrap();
    let selection = selected(&packs);
    assert_eq!(selection.pack_id(), "example-managed");

    let installed = catalog.ensure(&selection).unwrap();
    assert_eq!(installed.manifest, packs[0]);
    assert_eq!(
        fs::read(installed.root.join(&installed.manifest.entrypoint)).unwrap(),
        ENTRYPOINT
    );
    assert_eq!(fs::read(installed.root.join("LICENSE")).unwrap(), LICENSE);
    // A pack that is installed is verified and used as it is.
    assert_eq!(catalog.ensure(&selection).unwrap(), installed);

    // The native pack of the same index installs the same way.
    let native = PackSelection {
        manifest: packs[1].clone(),
    };
    let installed = catalog.ensure(&native).unwrap();
    assert!(installed.root.join("lib/libadapter.so").is_file());
}

/// A native accelerator pack that allocates its device memory itself is a
/// contract pack when it says so, and installs. An index with one that
/// neither says so nor uses the governed allocator is refused.
#[test]
fn a_native_accelerator_pack_may_own_its_device_memory() {
    let build = |root: &Path, signing: &SigningKey, backend: &str, allocation: &str| {
        let mut pack = contract_build(root, signing, backend, "cuda12", "cuda", false);
        pack["capabilities"]["governed_device_allocator"] = json!(false);
        pack["memory_behavior"]["device_allocation"] = json!(allocation);
        pack
    };
    let (_root, unruly) = catalog_of(
        |root, signing| vec![build(root, signing, "unruly", "host")],
        false,
    );
    let error = unruly.candidates().unwrap_err();
    assert!(
        error.contains("memory_behavior.device_allocation \"backend\""),
        "{error}"
    );

    let (_root, catalog) = catalog_of(
        |root, signing| vec![build(root, signing, "owner", "backend")],
        false,
    );
    let packs = catalog.candidates().unwrap();
    let backends: Vec<&str> = packs.iter().map(|pack| pack.backend.as_str()).collect();
    assert_eq!(backends, ["owner"]);
    let installed = catalog
        .ensure(&PackSelection {
            manifest: packs[0].clone(),
        })
        .unwrap();
    assert!(installed
        .root
        .join(&installed.manifest.entrypoint)
        .is_file());
}

#[test]
fn ensure_refuses_a_selection_that_is_not_the_signed_entry() {
    let (_root, catalog) = catalog_of(three_packs, false);
    let selection = selected(&catalog.candidates().unwrap());

    // The caller's manifest only names the pack: a changed copy is refused,
    // so what runs is always what the index signed.
    let mut changed = selection.clone();
    changed.manifest.entrypoint = "bin/other".to_string();
    assert_eq!(
        catalog.ensure(&changed).unwrap_err(),
        "backend pack example-managed/cu130 version 1.2.0 does not match its entry in the signed \
         index"
    );

    let mut unknown = selection.clone();
    unknown.manifest.pack_version = "9.9.9".to_string();
    assert_eq!(
        catalog.ensure(&unknown).unwrap_err(),
        "backend pack example-managed/cu130 version 9.9.9 is not in the signed index of this \
         Kapsl release"
    );
}

#[test]
fn an_offline_catalog_serves_only_what_is_installed() {
    let (root, online) = catalog_of(three_packs, false);
    let packs = online.candidates().unwrap();
    let managed = selected(&packs);
    let native = PackSelection {
        manifest: packs[1].clone(),
    };
    let installed = online.ensure(&native).unwrap();

    // The same cache, read without network access: the verified index and
    // the installed pack are used, and nothing is downloaded.
    let offline = SignedPackCatalog::new(BackendManager::for_test(
        root.path().join("cache"),
        RUNTIME,
        root.path().join("backend-index.json"),
        signing_key().verifying_key(),
        true,
    ));
    assert_eq!(offline.candidates().unwrap(), packs);
    assert_eq!(offline.ensure(&native).unwrap(), installed);
    let error = offline.ensure(&managed).unwrap_err();
    assert!(
        error.contains("backend `example-managed/cu130` is not installed and Kapsl is offline"),
        "{error}"
    );

    // Without a verified index in the cache there are no candidates.
    let (_root, never_online) = catalog_of(three_packs, true);
    assert_eq!(
        never_online.candidates().unwrap_err(),
        "no verified backend index is cached and Kapsl is offline"
    );
}

#[test]
fn a_managed_entry_must_speak_the_managed_protocol() {
    let (_root, catalog) = catalog_of(
        |root, signing| {
            let mut pack = contract_pack(root, signing, "example-managed", true);
            pack["adapter_abi"] = json!(STANDARD_NATIVE_ADAPTER_ABI);
            vec![pack]
        },
        false,
    );
    let error = catalog.candidates().unwrap_err();
    assert!(
        error.contains(
            "managed backend pack example-managed/cu130 must declare adapter_abi \
             `kapsl-managed-v1`"
        ),
        "{error}"
    );
}
