use super::*;
use crate::runtime::resources::Placement;
use kapsl_core::loader::Manifest;
use kapsl_core::ModelContract;
use kapsl_pack_manifest::{ExecutionMode, PackManifest};
use serde_json::{json, Value};

/// A package of a SafeTensors causal LM with `metadata` as its metadata YAML
/// (none when empty).
fn package(metadata: &str) -> Manifest {
    Manifest {
        project_name: "test-model".to_string(),
        framework: "safetensors".to_string(),
        version: "1.0.0".to_string(),
        created_at: String::new(),
        model_file: "model.safetensors".to_string(),
        format: Some("safetensors".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: (!metadata.is_empty())
            .then(|| yaml_serde::from_str(metadata).expect("metadata YAML")),
        hardware_requirements: kapsl_core::HardwareRequirements::default(),
        cron_jobs: Vec::new(),
    }
}

/// A valid manifest of a managed CUDA pack that serves SafeTensors causal-LM
/// generation at priority 50. `edit` changes the JSON before it is parsed
/// and validated.
fn pack(backend: &str, profile: &str, edit: impl FnOnce(&mut Value)) -> PackManifest {
    let mut manifest = json!({
        "schema_version": 1,
        "backend": backend,
        "profile": profile,
        "pack_version": "1.0.0",
        "runtime_abi": 1,
        "adapter_abi": "kapsl-managed-v1",
        "compatible_kapsl": "=0.3.3",
        "platform": "linux-x86_64",
        "architecture": "x86_64",
        "accelerator_profile": "cuda",
        "accelerator_requirements": { "kind": "cuda" },
        "minimum_cuda": "12.0",
        "execution_mode": "managed",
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
        "priority": 50,
        "entrypoint": "bin/adapter",
        "installed_bytes": 1024,
        "files": {
            "bin/adapter": "1".repeat(64),
            "LICENSE": "2".repeat(64)
        },
        "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
    });
    edit(&mut manifest);
    PackManifest::from_value(manifest).expect("a valid pack manifest")
}

/// `pack`, built for `accelerator` instead of CUDA.
fn on_accelerator(manifest: &mut Value, accelerator: &str) {
    manifest["accelerator_profile"] = json!(accelerator);
    manifest["accelerator_requirements"]["kind"] = json!(accelerator);
    if accelerator == "cpu" {
        manifest.as_object_mut().unwrap().remove("minimum_cuda");
    }
}

fn cuda_host() -> BackendTarget {
    BackendTarget {
        platform: "linux-x86_64".to_string(),
        architecture: "x86_64".to_string(),
        accelerator: BackendAccelerator::Cuda,
        cuda_version: Some("12.4".to_string()),
        driver_version: Some("550.54".to_string()),
    }
}

fn selector(target: BackendTarget) -> BackendSelector {
    BackendSelector::new(target, "0.3.3").unwrap()
}

fn causal_lm() -> ModelContract {
    ModelContract::from_manifest(&package(""))
}

fn contract(format: &str, model_type: &str, task: &str) -> ModelContract {
    ModelContract {
        format: format.to_string(),
        model_type: model_type.to_string(),
        task: task.to_string(),
    }
}

fn named(id: &str) -> BackendRequest {
    BackendRequest::Pack(id.to_string())
}

const SERVES: &str = "format=safetensors model_type=causal-lm task=generate on linux-x86_64 (cuda)";

// --- The request ---

#[test]
fn a_backend_request_is_auto_or_a_backend_id() {
    assert_eq!(BackendRequest::parse("auto"), Ok(BackendRequest::Auto));
    assert_eq!(BackendRequest::parse(" Auto "), Ok(BackendRequest::Auto));
    assert_eq!(BackendRequest::parse("vLLM"), Ok(named("vllm")));
    // Ids are opaque: three spellings are three ids until a pack lists them
    // as its aliases.
    for id in ["llama_cpp", "llama-cpp", "llama.cpp", "0day"] {
        assert_eq!(BackendRequest::parse(id), Ok(named(id)), "{id}");
    }
    let too_long = "a".repeat(129);
    for invalid in [
        "",
        "  ",
        "-vllm",
        ".vllm",
        "a b",
        "a/b",
        "ünï",
        too_long.as_str(),
    ] {
        let error = BackendRequest::parse(invalid).unwrap_err();
        assert!(error.contains("is not a backend"), "{invalid:?}: {error}");
    }
    assert_eq!(
        BackendRequest::parse(&"a".repeat(128)),
        Ok(named(&"a".repeat(128)))
    );

    assert_eq!(BackendRequest::Auto.pack_id(), None);
    assert_eq!(named("vllm").pack_id(), Some("vllm"));
}

#[test]
fn a_backend_request_reads_and_writes_as_its_text() {
    assert_eq!(named("vllm").to_string(), "vllm");
    assert_eq!(BackendRequest::Auto.to_string(), "auto");
    assert_eq!("SGLang".parse::<BackendRequest>(), Ok(named("sglang")));

    assert_eq!(serde_json::to_value(named("vllm")).unwrap(), json!("vllm"));
    assert_eq!(
        serde_json::to_value(BackendRequest::Auto).unwrap(),
        json!("auto")
    );
    let read = |value: Value| serde_json::from_value::<BackendRequest>(value);
    assert_eq!(read(json!("AUTO")).unwrap(), BackendRequest::Auto);
    assert_eq!(read(json!("llama.cpp")).unwrap(), named("llama.cpp"));
    assert!(read(json!("not a backend")).is_err());
    assert!(read(json!(3)).is_err());
}

#[test]
fn the_load_request_decides_then_the_package_then_auto() {
    let silent = package("");
    assert_eq!(
        backend_request_for(&silent, None),
        Ok((BackendRequest::Auto, BackendSource::Auto))
    );
    assert_eq!(
        backend_request_for(&silent, Some(&named("vllm"))),
        Ok((named("vllm"), BackendSource::LoadRequest))
    );

    let names_one = package("serving:\n  backend: SGLang\n");
    assert_eq!(
        backend_request_for(&names_one, None),
        Ok((named("sglang"), BackendSource::Package))
    );
    assert_eq!(
        backend_request_for(&names_one, Some(&named("vllm"))),
        Ok((named("vllm"), BackendSource::LoadRequest))
    );
    // A requested `auto` undoes the package's choice.
    assert_eq!(
        backend_request_for(&names_one, Some(&BackendRequest::Auto)),
        Ok((BackendRequest::Auto, BackendSource::LoadRequest))
    );

    // Metadata that says nothing about the backend leaves it to the engine.
    let other_metadata = package("serving:\n  vllm:\n    max_num_seqs: 8\nauthor: someone\n");
    assert_eq!(
        backend_request_for(&other_metadata, None),
        Ok((BackendRequest::Auto, BackendSource::Auto))
    );

    assert_eq!(BackendSource::LoadRequest.as_str(), "load_request");
    assert_eq!(BackendSource::Package.as_str(), "package");
    assert_eq!(BackendSource::Auto.as_str(), "auto");
}

#[test]
fn backend_pack_is_the_same_request_as_backend() {
    let request = |metadata: &str| package_backend_request(&package(metadata));
    assert_eq!(
        request("serving:\n  backend_pack: onnxruntime\n"),
        Ok(Some(named("onnxruntime")))
    );
    assert_eq!(
        request("serving:\n  backend: vllm\n  backend_pack: VLLM\n"),
        Ok(Some(named("vllm")))
    );
    // A named backend stands over `auto` in the other key.
    assert_eq!(
        request("serving:\n  backend: auto\n  backend_pack: onnxruntime\n"),
        Ok(Some(named("onnxruntime")))
    );
    assert_eq!(
        request("serving:\n  backend: vllm\n  backend_pack: auto\n"),
        Ok(Some(named("vllm")))
    );
    // The package asked for `auto` itself: that is still its request.
    assert_eq!(
        request("serving:\n  backend: auto\n"),
        Ok(Some(BackendRequest::Auto))
    );
    assert_eq!(
        request("serving:\n  backend: auto\n  backend_pack: auto\n"),
        Ok(Some(BackendRequest::Auto))
    );
    assert_eq!(request(""), Ok(None));

    assert_eq!(
        request("serving:\n  backend: vllm\n  backend_pack: sglang\n"),
        Err(
            "metadata.serving.backend `vllm` and metadata.serving.backend_pack `sglang` name \
             different backends; keep one of them"
                .to_string()
        )
    );
}

#[test]
fn a_package_request_that_cannot_be_read_is_refused() {
    let refused = |metadata: &str| backend_request_for(&package(metadata), None).unwrap_err();
    assert_eq!(
        refused("serving: vllm\n"),
        "metadata.serving must be an object"
    );
    assert_eq!(
        refused("serving:\n  backend: 3\n"),
        "metadata.serving.backend must be a string: `auto` or a backend id"
    );
    let invalid = refused("serving:\n  backend_pack: 'not a backend'\n");
    assert!(
        invalid.starts_with("metadata.serving.backend_pack: `not a backend` is not a backend"),
        "{invalid}"
    );

    // The load request replaces the package's request whole, so it also
    // stands in for one that cannot be read.
    let two_backends = package("serving:\n  backend: vllm\n  backend_pack: sglang\n");
    assert!(backend_request_for(&two_backends, None).is_err());
    assert_eq!(
        backend_request_for(&two_backends, Some(&named("vllm"))),
        Ok((named("vllm"), BackendSource::LoadRequest))
    );
}

// --- The selector ---

#[test]
fn auto_takes_the_compatible_pack_with_the_highest_priority() {
    let packs = [
        // Nothing but the priority ranks one backend against another.
        pack("beta", "cu12", |manifest| {
            manifest["priority"] = json!(40);
            manifest["pack_version"] = json!("9.0.0");
        }),
        pack("alpha", "cu12", |_| {}),
        pack("delta", "cu12", |manifest| manifest["priority"] = json!(-5)),
    ];
    let decision = selector(cuda_host())
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.requested, BackendRequest::Auto);
    assert_eq!(decision.source, BackendSource::Auto);
    assert_eq!(decision.selected.pack_id(), "alpha");
    assert_eq!(decision.selected.profile(), "cu12");
    assert_eq!(decision.selected.execution_mode(), ExecutionMode::Managed);
    assert_eq!(decision.selected.manifest, packs[1]);
    assert_eq!(
        decision.reason,
        format!("automatic backend selection: alpha/cu12 version 1.0.0 serves {SERVES}")
    );
}

#[test]
fn a_named_backend_is_chosen_whatever_its_priority() {
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("beta", "cu12", |manifest| manifest["priority"] = json!(40)),
    ];
    let selector = selector(cuda_host());
    let requested = selector
        .select(
            &packs,
            &causal_lm(),
            &named("beta"),
            BackendSource::LoadRequest,
        )
        .unwrap();
    assert_eq!(requested.selected.pack_id(), "beta");
    assert_eq!(
        requested.reason,
        format!("the load request names backend `beta`: beta/cu12 version 1.0.0 serves {SERVES}")
    );

    let packaged = selector
        .select(&packs, &causal_lm(), &named("beta"), BackendSource::Package)
        .unwrap();
    assert_eq!(packaged.selected.pack_id(), "beta");
    assert_eq!(
        packaged.reason,
        format!("the package names backend `beta`: beta/cu12 version 1.0.0 serves {SERVES}")
    );
}

#[test]
fn an_alias_names_the_backend() {
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("gamma", "cu12", |manifest| {
            manifest["aliases"] = json!(["gamma_cpp", "gamma.cpp"]);
            manifest["priority"] = json!(10);
        }),
    ];
    for id in ["gamma", "gamma_cpp", "gamma.cpp"] {
        let decision = selector(cuda_host())
            .select(&packs, &causal_lm(), &named(id), BackendSource::Package)
            .unwrap();
        assert_eq!(decision.selected.pack_id(), "gamma", "{id}");
        assert_eq!(decision.requested, named(id));
    }
}

#[test]
fn an_unknown_backend_is_refused_with_the_known_ones() {
    let packs = [
        pack("beta", "cu12", |_| {}),
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cu13", |_| {}),
    ];
    let selector = selector(cuda_host());
    let refused = |packs: &[PackManifest], source| {
        selector
            .select(packs, &causal_lm(), &named("nope"), source)
            .unwrap_err()
    };
    assert_eq!(
        refused(&packs, BackendSource::LoadRequest),
        "the load request names backend `nope`, but no backend pack has that id or alias; the \
         backends are: alpha, beta"
    );
    assert_eq!(
        refused(&packs, BackendSource::Package),
        "the package names backend `nope`, but no backend pack has that id or alias; the \
         backends are: alpha, beta"
    );
    assert_eq!(
        refused(&[], BackendSource::LoadRequest),
        "the load request names backend `nope`, but no backend pack has that id or alias; \
         there are no backend packs"
    );
}

#[test]
fn a_pack_must_serve_the_format_the_model_type_and_the_task() {
    let packs = [pack("alpha", "cu12", |manifest| {
        manifest["tasks"] = json!(["generate", "embed"]);
    })];
    let selector = selector(cuda_host());
    let auto = |contract: &ModelContract| {
        selector.select(&packs, contract, &BackendRequest::Auto, BackendSource::Auto)
    };
    assert!(auto(&contract("safetensors", "causal-lm", "embed")).is_ok());

    // Under `auto` a pack that does not serve the model never was a candidate.
    assert_eq!(
        auto(&contract("gguf", "causal-lm", "generate")).unwrap_err(),
        "automatic backend selection found no backend pack that can serve format=gguf \
         model_type=causal-lm task=generate on linux-x86_64 (cuda); no backend pack serves \
         this model"
    );
    assert!(auto(&contract("safetensors", "embedding", "embed")).is_err());
    assert!(auto(&contract("safetensors", "causal-lm", "classify")).is_err());

    // A named backend says why each of its packs was refused.
    let pinned = |contract: &ModelContract| {
        selector
            .select(
                &packs,
                contract,
                &named("alpha"),
                BackendSource::LoadRequest,
            )
            .unwrap_err()
    };
    assert_eq!(
        pinned(&contract("gguf", "causal-lm", "generate")),
        "the load request names backend `alpha`, but none of its packs can serve format=gguf \
         model_type=causal-lm task=generate on linux-x86_64 (cuda); rejected: alpha/cu12: does \
         not serve format `gguf`"
    );
    assert!(pinned(&contract("safetensors", "embedding", "embed"))
        .ends_with("rejected: alpha/cu12: does not serve model type `embedding`"));
    assert!(pinned(&contract("safetensors", "causal-lm", "classify"))
        .ends_with("rejected: alpha/cu12: does not serve task `classify`"));
}

#[test]
fn a_pack_without_model_types_serves_every_type_of_its_formats() {
    let packs = [pack("opaque", "cu12", |manifest| {
        manifest.as_object_mut().unwrap().remove("model_types");
        manifest["formats"] = json!(["onnx"]);
        manifest["tasks"] = json!(["forward"]);
    })];
    let selector = selector(cuda_host());
    for model_type in ["opaque", "detector", "anything-else"] {
        let decision = selector.select(
            &packs,
            &contract("onnx", model_type, "forward"),
            &BackendRequest::Auto,
            BackendSource::Auto,
        );
        assert_eq!(
            decision.unwrap().selected.pack_id(),
            "opaque",
            "{model_type}"
        );
    }
}

#[test]
fn a_pack_must_run_on_this_host() {
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cu13", |manifest| {
            manifest["minimum_cuda"] = json!("13.0")
        }),
        pack("alpha", "arm", |manifest| {
            manifest["platform"] = json!("linux-aarch64");
            manifest["architecture"] = json!("aarch64");
        }),
    ];
    // The CUDA 12.4 host runs only the first pack.
    let decision = selector(cuda_host())
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cu12");

    // A CPU host runs none, and hears why for each pack that serves the model.
    let cpu_host = BackendTarget::from_triple("linux-x86_64-cpu").unwrap();
    assert_eq!(
        selector(cpu_host)
            .select(
                &packs,
                &causal_lm(),
                &BackendRequest::Auto,
                BackendSource::Auto
            )
            .unwrap_err(),
        "automatic backend selection found no backend pack that can serve format=safetensors \
         model_type=causal-lm task=generate on linux-x86_64 (cpu); rejected: alpha/cu12: \
         accelerator profile cuda does not match cpu; alpha/cu13: accelerator profile cuda does \
         not match cpu"
    );
    // The packs of other platforms are named only when there is none for
    // this one.
    assert_eq!(
        selector(cuda_host())
            .select(
                &packs[2..],
                &causal_lm(),
                &named("alpha"),
                BackendSource::LoadRequest
            )
            .unwrap_err(),
        format!(
            "the load request names backend `alpha`, but none of its packs can serve {SERVES}; \
             rejected: alpha/arm: platform linux-aarch64 does not match linux-x86_64"
        )
    );

    let old_cuda = BackendTarget {
        cuda_version: Some("11.8".to_string()),
        ..cuda_host()
    };
    let error = selector(old_cuda)
        .select(
            &packs,
            &causal_lm(),
            &named("alpha"),
            BackendSource::Package,
        )
        .unwrap_err();
    assert!(
        error.starts_with("the package names backend `alpha`, but none of its packs can serve"),
        "{error}"
    );
    assert!(
        error.contains("alpha/cu12: CUDA 12.0 or newer is required; detected 11.8"),
        "{error}"
    );
}

#[test]
fn a_cpu_pack_serves_a_cpu_host() {
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cpu", |manifest| on_accelerator(manifest, "cpu")),
    ];
    let cpu_host = BackendTarget::from_triple("linux-x86_64-cpu").unwrap();
    let decision = selector(cpu_host)
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cpu");
    // A CUDA host takes the backend's CUDA pack.
    let decision = selector(cuda_host())
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cu12");
}

#[test]
fn a_cpu_pack_serves_an_accelerator_host_only_for_a_backend_without_accelerator_packs() {
    // A backend that is built for the CPU alone runs on every host of its
    // platform: its pack needs no accelerator.
    let cpu_only = [pack("gamma", "cpu", |manifest| {
        on_accelerator(manifest, "cpu")
    })];
    for host in [
        cuda_host(),
        BackendTarget::from_triple("linux-x86_64-tensorrt").unwrap(),
    ] {
        let decision = selector(host)
            .select(
                &cpu_only,
                &causal_lm(),
                &BackendRequest::Auto,
                BackendSource::Auto,
            )
            .unwrap();
        assert_eq!(decision.selected.profile(), "cpu");
    }
    // Not on another platform.
    let arm = BackendTarget {
        platform: "linux-aarch64".to_string(),
        architecture: "aarch64".to_string(),
        ..cuda_host()
    };
    let error = selector(arm)
        .select(
            &cpu_only,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap_err();
    assert!(
        error.contains("gamma/cpu: platform linux-x86_64 does not match linux-aarch64"),
        "{error}"
    );

    // A backend that has a CUDA pack is not served from its CPU pack on a
    // CUDA host the CUDA pack does not fit: the load is refused, with both
    // reasons, and does not land on the CPU.
    let both = [
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cpu", |manifest| on_accelerator(manifest, "cpu")),
    ];
    let old_cuda = BackendTarget {
        cuda_version: Some("11.8".to_string()),
        ..cuda_host()
    };
    assert_eq!(
        selector(old_cuda)
            .select(
                &both,
                &causal_lm(),
                &BackendRequest::Auto,
                BackendSource::Auto
            )
            .unwrap_err(),
        "automatic backend selection found no backend pack that can serve format=safetensors \
         model_type=causal-lm task=generate on linux-x86_64 (cuda); rejected: alpha/cu12: CUDA \
         12.0 or newer is required; detected 11.8; alpha/cpu: is built for the CPU, and a load \
         on a cuda host does not fall back to the CPU of a backend that has packs for an \
         accelerator"
    );
    // The CUDA pack of another model does not count: for this model the
    // backend is built for the CPU alone.
    let other_model = [
        pack("alpha", "cu12", |manifest| {
            manifest["formats"] = json!(["gguf"])
        }),
        pack("alpha", "cpu", |manifest| on_accelerator(manifest, "cpu")),
    ];
    let decision = selector(cuda_host())
        .select(
            &other_model,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cpu");

    // Between two backends only the priority ranks, whatever they are built
    // for.
    let two_backends = [
        pack("alpha", "cu12", |_| {}),
        pack("gamma", "cpu", |manifest| on_accelerator(manifest, "cpu")),
    ];
    let error = selector(cuda_host())
        .select(
            &two_backends,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap_err();
    assert!(
        error.contains("ambiguous between equally ranked packs")
            && error.contains("alpha/cu12, gamma/cpu"),
        "{error}"
    );
    let decision = selector(cuda_host())
        .select(
            &two_backends,
            &causal_lm(),
            &named("gamma"),
            BackendSource::Package,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cpu");
}

#[test]
fn a_pack_must_accept_this_engine_version() {
    let packs = [
        pack("alpha", "next", |manifest| {
            manifest["compatible_kapsl"] = json!("=0.3.4");
            manifest["priority"] = json!(90);
        }),
        pack("alpha", "broken", |manifest| {
            manifest["compatible_kapsl"] = json!("not a requirement");
            manifest["priority"] = json!(80);
        }),
        pack("alpha", "range", |manifest| {
            manifest["compatible_kapsl"] = json!(">=0.3.3, <0.4.0");
        }),
    ];
    let decision = selector(cuda_host())
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "range");

    let error = BackendSelector::new(cuda_host(), "0.3.2")
        .unwrap()
        .select(
            &packs,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap_err();
    assert!(
        error.contains("alpha/next: requires Kapsl `=0.3.4`, runtime is 0.3.2"),
        "{error}"
    );
    assert!(
        error.contains("alpha/broken: invalid compatible_kapsl requirement `not a requirement`"),
        "{error}"
    );
    assert!(
        error.contains("alpha/range: requires Kapsl `>=0.3.3, <0.4.0`, runtime is 0.3.2"),
        "{error}"
    );

    let error = BackendSelector::new(cuda_host(), "0.3").unwrap_err();
    assert!(
        error.starts_with("runtime version `0.3` is not valid semver: "),
        "{error}"
    );
}

#[test]
fn one_backend_prefers_the_newest_pack() {
    let packs = [
        pack("alpha", "cu126", |manifest| {
            manifest["pack_version"] = json!("1.9.0")
        }),
        pack("alpha", "cu124", |manifest| {
            manifest["pack_version"] = json!("1.10.0")
        }),
    ];
    let decision = selector(cuda_host())
        .select(
            &packs,
            &causal_lm(),
            &named("alpha"),
            BackendSource::LoadRequest,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cu124");
}

/// The CPU, CUDA and TensorRT builds of one backend, at one priority.
fn three_builds() -> [PackManifest; 3] {
    [
        pack("onnx", "cpu", |manifest| on_accelerator(manifest, "cpu")),
        pack("onnx", "cuda12", |_| {}),
        pack("onnx", "tensorrt10", |manifest| {
            on_accelerator(manifest, "tensorrt")
        }),
    ]
}

/// The build of [`three_builds`] chosen on `target` for a package that
/// names the providers `names`, first the preferred one.
fn chosen(target: BackendTarget, names: &[&str]) -> Result<String, String> {
    let mut manifest = package("");
    let requirements = &mut manifest.hardware_requirements;
    requirements.preferred_provider = names.first().map(|name| name.to_string());
    requirements.fallback_providers = names.iter().skip(1).map(|name| name.to_string()).collect();
    selector(target)
        .preferring(AcceleratorPreference::of(&manifest))
        .select(
            &three_builds(),
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .map(|decision| decision.selected.profile().to_string())
}

#[test]
fn the_packages_provider_order_picks_the_build() {
    let cpu_host = BackendTarget {
        accelerator: BackendAccelerator::Cpu,
        cuda_version: None,
        driver_version: None,
        ..cuda_host()
    };
    let tensorrt_host = BackendTarget::from_triple("linux-x86_64-tensorrt").unwrap();

    // A package that names no provider leaves it to the host, and never
    // gets TensorRT.
    assert_eq!(chosen(cuda_host(), &[]).unwrap(), "cuda12");
    assert_eq!(chosen(tensorrt_host, &[]).unwrap(), "cuda12");
    assert_eq!(chosen(cpu_host.clone(), &[]).unwrap(), "cpu");
    // A CPU wish gets the CPU pack on a GPU host.
    assert_eq!(chosen(cuda_host(), &["cpu"]).unwrap(), "cpu");
    assert_eq!(chosen(cuda_host(), &["cpu", "cuda"]).unwrap(), "cpu");
    // The first named build that runs here wins.
    assert_eq!(chosen(cuda_host(), &["cuda", "cpu"]).unwrap(), "cuda12");
    assert_eq!(chosen(cpu_host.clone(), &["cuda", "cpu"]).unwrap(), "cpu");
    // TensorRT when the package names it, on a CUDA host too.
    assert_eq!(
        chosen(cuda_host(), &["tensorrt", "cuda"]).unwrap(),
        "tensorrt10"
    );
    assert_eq!(
        chosen(cuda_host(), &["cuda", "tensorrt"]).unwrap(),
        "cuda12"
    );
    // A name that is no pack build is left out.
    assert_eq!(chosen(cuda_host(), &["metal", " CPU "]).unwrap(), "cpu");
    assert_eq!(chosen(cuda_host(), &["coreml"]).unwrap(), "cuda12");

    // Nothing the package names runs here.
    let error = chosen(cpu_host, &["cuda"]).unwrap_err();
    assert!(
        error.contains("onnx/cpu: is built for cpu, and the package asks for cuda"),
        "{error}"
    );
    assert!(
        error.contains(
            "onnx/tensorrt10: is built for TensorRT, which serves only a package that names \
             `tensorrt` among its providers"
        ),
        "{error}"
    );
}

#[test]
fn equally_ranked_packs_are_refused_as_ambiguous() {
    let packs = [
        // Not even a newer version ranks one backend above another.
        pack("beta", "cu12", |manifest| {
            manifest["pack_version"] = json!("2.0.0")
        }),
        pack("alpha", "cu12", |_| {}),
        pack("delta", "cu12", |manifest| manifest["priority"] = json!(10)),
    ];
    let selector = selector(cuda_host());
    assert_eq!(
        selector
            .select(
                &packs,
                &causal_lm(),
                &BackendRequest::Auto,
                BackendSource::Auto
            )
            .unwrap_err(),
        format!(
            "backend selection is ambiguous between equally ranked packs for {SERVES}: \
             beta/cu12, alpha/cu12; name one backend, or give the packs distinct priorities"
        )
    );
    // Naming one of them settles it.
    for id in ["alpha", "beta"] {
        let decision = selector
            .select(&packs, &causal_lm(), &named(id), BackendSource::LoadRequest)
            .unwrap();
        assert_eq!(decision.selected.pack_id(), id);
    }

    // Two builds of one backend that nothing tells apart stay ambiguous even
    // when the backend is named.
    let packs = [
        pack("alpha", "cu124", |_| {}),
        pack("alpha", "cu126", |_| {}),
    ];
    assert_eq!(
        selector
            .select(
                &packs,
                &causal_lm(),
                &named("alpha"),
                BackendSource::LoadRequest
            )
            .unwrap_err(),
        format!(
            "backend selection is ambiguous between equally ranked packs for {SERVES}: \
             alpha/cu124, alpha/cu126; name one backend, or give the packs distinct priorities"
        )
    );
}

// --- The placement ---

/// `pack`, run in a container image. A container pack takes no part in the
/// engine's KV memory.
fn in_container(manifest: &mut Value) {
    manifest["container"] = json!({
        "image": format!("ghcr.io/example/alpha@sha256:{}", "4".repeat(64)),
        "image_bytes": 1
    });
    manifest["capabilities"]["kv_participation"] = json!(false);
}

#[test]
fn a_load_gets_a_pack_of_the_placement_it_asks_for() {
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cu12-container", in_container),
    ];
    let chosen = |placement, request: &BackendRequest| {
        selector(cuda_host())
            .placing(placement)
            .select(&packs, &causal_lm(), request, BackendSource::LoadRequest)
            .map(|decision| decision.selected.profile().to_string())
    };
    for request in [BackendRequest::Auto, named("alpha")] {
        // Asking for nothing keeps the pack that runs outside a container:
        // the two are not level.
        assert_eq!(chosen(None, &request).unwrap(), "cu12");
        assert_eq!(chosen(Some(Placement::Process), &request).unwrap(), "cu12");
        assert_eq!(
            chosen(Some(Placement::Container), &request).unwrap(),
            "cu12-container"
        );
    }

    // A placement none of the packs runs in is refused, with the ones they
    // run in.
    let outside = [pack("alpha", "cu12", |_| {})];
    assert_eq!(
        selector(cuda_host())
            .placing(Some(Placement::Container))
            .select(
                &outside,
                &causal_lm(),
                &named("alpha"),
                BackendSource::LoadRequest
            )
            .unwrap_err(),
        "the load request names backend `alpha`, which cannot run in a container on \
         linux-x86_64 (cuda); set the placement to `process`"
    );
    let inside = [pack("alpha", "cu12-container", in_container)];
    for placement in [Placement::Process, Placement::Native] {
        assert_eq!(
            selector(cuda_host())
                .placing(Some(placement))
                .select(
                    &inside,
                    &causal_lm(),
                    &BackendRequest::Auto,
                    BackendSource::Auto
                )
                .unwrap_err(),
            format!(
                "automatic backend selection found no backend pack that can serve \
                 format=safetensors model_type=causal-lm task=generate {} on linux-x86_64 \
                 (cuda); set the placement to `container`",
                placement.described()
            )
        );
    }
    // A backend that has only a container pack still gets it when the load
    // asks for nothing.
    let decision = selector(cuda_host())
        .select(
            &inside,
            &causal_lm(),
            &BackendRequest::Auto,
            BackendSource::Auto,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cu12-container");
}

#[test]
fn a_refused_placement_names_only_the_ones_that_run_on_this_host() {
    // A release has the CPU build of a backend for each platform, under one
    // name. The Linux packs run elsewhere, also in a container.
    let on = |platform: &str| {
        let (_, architecture) = platform.rsplit_once('-').unwrap();
        let (platform, architecture) = (json!(platform), json!(architecture));
        pack("alpha", "cpu", |manifest| {
            on_accelerator(manifest, "cpu");
            manifest["aliases"] = json!(["al.pha"]);
            manifest["platform"] = platform;
            manifest["architecture"] = architecture;
        })
    };
    let packs = [
        on("linux-x86_64"),
        on("linux-aarch64"),
        on("macos-aarch64"),
        on("windows-x86_64"),
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cu12-container", in_container),
    ];
    let windows = selector(BackendTarget::from_triple("windows-x86_64-cpu").unwrap());
    let refusal = |placement, contract: &ModelContract| {
        windows
            .placing(placement)
            .select(
                &packs,
                contract,
                &named("al.pha"),
                BackendSource::LoadRequest,
            )
            .unwrap_err()
    };
    assert_eq!(
        refusal(Some(Placement::Container), &causal_lm()),
        "the load request names backend `al.pha`, which cannot run in a container on \
         windows-x86_64 (cpu); set the placement to `process`"
    );
    // A model the backend does not serve is refused once, not for each
    // platform, whatever placement the load asks for.
    for placement in [None, Some(Placement::Container)] {
        assert_eq!(
            refusal(placement, &contract("gguf", "causal-lm", "generate")),
            "the load request names backend `al.pha`, but none of its packs can serve \
             format=gguf model_type=causal-lm task=generate on windows-x86_64 (cpu); rejected: \
             alpha/cpu: does not serve format `gguf`"
        );
    }

    // A load on a CUDA host does not land on the CPU build of a backend with
    // a CUDA build, so where that one runs is no answer.
    let packs = [
        pack("alpha", "cpu", |manifest| on_accelerator(manifest, "cpu")),
        pack("alpha", "cu12-container", in_container),
    ];
    assert_eq!(
        selector(cuda_host())
            .placing(Some(Placement::Native))
            .select(
                &packs,
                &causal_lm(),
                &named("alpha"),
                BackendSource::Package
            )
            .unwrap_err(),
        "the package names backend `alpha`, which cannot run inside the engine on linux-x86_64 \
         (cuda); set the placement to `container`"
    );
}

#[test]
fn a_container_load_does_not_fall_back_to_the_cpu_of_an_accelerated_backend() {
    // The backend has a CUDA build, outside a container only: a container
    // load on a CUDA host does not land on its CPU container pack.
    let packs = [
        pack("alpha", "cu12", |_| {}),
        pack("alpha", "cpu-container", |manifest| {
            on_accelerator(manifest, "cpu");
            in_container(manifest);
        }),
    ];
    let error = selector(cuda_host())
        .placing(Some(Placement::Container))
        .select(
            &packs,
            &causal_lm(),
            &named("alpha"),
            BackendSource::LoadRequest,
        )
        .unwrap_err();
    assert!(
        error.contains("alpha/cpu-container: is built for the CPU, and a load on a cuda host"),
        "{error}"
    );
    // A package that asks for the CPU gets it.
    let mut manifest = package("");
    manifest.hardware_requirements.preferred_provider = Some("cpu".to_string());
    let decision = selector(cuda_host())
        .preferring(AcceleratorPreference::of(&manifest))
        .placing(Some(Placement::Container))
        .select(
            &packs,
            &causal_lm(),
            &named("alpha"),
            BackendSource::LoadRequest,
        )
        .unwrap();
    assert_eq!(decision.selected.profile(), "cpu-container");
}

// --- The settings ---

#[test]
fn an_override_is_a_key_and_a_json_value() {
    let read = |text: &str| text.parse::<SettingOverride>().unwrap();
    for (text, key, value) in [
        ("max_num_seqs=8", "max_num_seqs", json!(8)),
        ("enforce_eager=true", "enforce_eager", json!(true)),
        ("ratio=0.5", "ratio", json!(0.5)),
        ("devices=[0, 1]", "devices", json!([0, 1])),
        ("limits={\"rss\": 1}", "limits", json!({ "rss": 1 })),
        // Anything that is not JSON is a string, as written.
        ("dtype=bfloat16", "dtype", json!("bfloat16")),
        ("prompt=hello world", "prompt", json!("hello world")),
        ("quoted=\"8\"", "quoted", json!("8")),
        ("empty=", "empty", json!("")),
        ("expr=a=b", "expr", json!("a=b")),
        (" spaced =1", "spaced", json!(1)),
        ("unset=null", "unset", Value::Null),
    ] {
        let setting = read(text);
        assert_eq!(
            (setting.key.as_str(), &setting.value),
            (key, &value),
            "{text}"
        );
    }
    assert_eq!(
        "max_num_seqs".parse::<SettingOverride>().unwrap_err(),
        "pack setting `max_num_seqs` must be written <key>=<value>"
    );
    assert_eq!(
        " =3".parse::<SettingOverride>().unwrap_err(),
        "pack setting ` =3` has no key"
    );
}

#[test]
fn settings_come_from_the_packs_section_of_the_package() {
    let gamma = pack("gamma", "cu12", |manifest| {
        manifest["aliases"] = json!(["gamma_cpp"]);
    });
    let settings = |metadata: &str| PackSettings::for_pack(&package(metadata), &gamma, &[]);

    let declared = settings(
        "serving:\n  backend: gamma\n  gamma:\n    n_ctx: 4096\n    flash_attention: true\n    \
         stop: [a, b]\n  other:\n    n_ctx: 1\n",
    )
    .unwrap();
    assert_eq!(
        Value::Object(declared.as_object().clone()),
        json!({ "n_ctx": 4096, "flash_attention": true, "stop": ["a", "b"] })
    );
    assert_eq!(declared.get("n_ctx"), Some(&json!(4096)));
    assert_eq!(declared.get("missing"), None);
    assert!(!declared.is_empty());

    // An alias names the section as well as the backend id does.
    let by_alias = settings("serving:\n  gamma_cpp:\n    n_ctx: 2048\n").unwrap();
    assert_eq!(
        by_alias.into_object(),
        json!({ "n_ctx": 2048 }).as_object().unwrap().clone()
    );

    // No metadata, no `serving`, or no section for this pack: no settings.
    for metadata in [
        "",
        "author: someone\n",
        "serving:\n  other:\n    n_ctx: 1\n",
    ] {
        assert_eq!(
            settings(metadata),
            Ok(PackSettings::default()),
            "{metadata:?}"
        );
    }
}

#[test]
fn a_settings_section_that_cannot_be_read_is_refused() {
    let gamma = pack("gamma", "cu12", |manifest| {
        manifest["aliases"] = json!(["gamma_cpp"]);
    });
    let refused =
        |metadata: &str| PackSettings::for_pack(&package(metadata), &gamma, &[]).unwrap_err();
    assert_eq!(
        refused("serving:\n  gamma: 3\n"),
        "metadata.serving.gamma must be an object of settings for backend `gamma`"
    );
    assert_eq!(
        refused("serving:\n  gamma:\n    n_ctx: 1\n  gamma_cpp:\n    n_ctx: 2\n"),
        "metadata.serving.gamma and metadata.serving.gamma_cpp both hold settings for backend \
         `gamma`; keep one of them"
    );
    assert_eq!(
        refused("serving: gamma\n"),
        "metadata.serving must be an object"
    );
    let error = refused("serving:\n  gamma:\n    ? [1, 2]\n    : 3\n");
    assert!(
        error.starts_with("metadata.serving.gamma cannot be read as settings: "),
        "{error}"
    );
}

#[test]
fn overrides_replace_add_and_remove_settings() {
    let gamma = pack("gamma", "cu12", |_| {});
    let model = package("serving:\n  gamma:\n    n_ctx: 4096\n    flash_attention: true\n");
    let overrides: Vec<SettingOverride> = [
        "n_ctx=8192",
        "threads=4",
        "flash_attention=null",
        // The last override of a key stands.
        "threads=6",
        "never_set=null",
    ]
    .iter()
    .map(|text| text.parse().unwrap())
    .collect();
    let settings = PackSettings::for_pack(&model, &gamma, &overrides).unwrap();
    assert_eq!(
        Value::Object(settings.into_object()),
        json!({ "n_ctx": 8192, "threads": 6 })
    );

    // Overrides alone are the settings of a package that declares none.
    let settings = PackSettings::for_pack(&package(""), &gamma, &overrides[..2]).unwrap();
    assert_eq!(
        Value::Object(settings.into_object()),
        json!({ "n_ctx": 8192, "threads": 4 })
    );
}

#[test]
fn the_keys_that_name_the_backend_are_never_a_settings_section() {
    // `backend` is a valid backend id, and `metadata.serving.backend` is the
    // package's request, not this pack's settings.
    let backend = pack("backend", "cu12", |manifest| {
        manifest["aliases"] = json!(["backend_pack"]);
    });
    let model = package("serving:\n  backend: backend\n  backend_pack: backend\n");
    assert_eq!(
        PackSettings::for_pack(&model, &backend, &[]),
        Ok(PackSettings::default())
    );
    assert_eq!(package_backend_request(&model), Ok(Some(named("backend"))));
}

/// A settings schema with the keywords the published packs use: references
/// into `$defs`, `oneOf`, `not` and a closed set of keys.
fn gamma_settings_schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "n_ctx": { "type": "integer", "minimum": 1 },
            "flash_attention": { "type": "boolean" },
            "stop": { "type": "array", "items": { "type": "string" } },
            "fraction": { "type": "number", "minimum": 0.1, "maximum": 0.9 },
            "cache": {
                "oneOf": [{ "$ref": "#/$defs/auto" }, { "$ref": "#/$defs/fixed" }]
            }
        },
        "not": { "required": ["fraction", "cache"] },
        "$defs": {
            "auto": {
                "type": "object",
                "additionalProperties": false,
                "required": ["mode"],
                "properties": {
                    "mode": { "const": "auto" },
                    "headroom_percent": { "type": "integer", "minimum": 0, "maximum": 100 }
                }
            },
            "fixed": {
                "type": "object",
                "additionalProperties": false,
                "required": ["mode", "bytes"],
                "properties": {
                    "mode": { "const": "fixed" },
                    "bytes": { "type": "integer", "minimum": 1 }
                }
            }
        }
    })
}

#[test]
fn settings_are_checked_against_the_packs_settings_schema() {
    let gamma = pack("gamma", "cu12", |manifest| {
        manifest["settings_schema"] = gamma_settings_schema();
    });
    let settings = |metadata: &str, overrides: &[&str]| {
        let overrides: Vec<SettingOverride> =
            overrides.iter().map(|text| text.parse().unwrap()).collect();
        PackSettings::for_pack(&package(metadata), &gamma, &overrides)
    };
    let refused = |metadata: &str, overrides: &[&str]| {
        let error = settings(metadata, overrides).unwrap_err();
        let rest = error
            .strip_prefix("the settings for backend `gamma` are not valid for pack `gamma/cu12`: ")
            .unwrap_or_else(|| panic!("{error}"));
        rest.to_string()
    };

    // Settings the schema accepts pass unchanged, from the package and from
    // the operator. So do no settings at all.
    let accepted = settings(
        "serving:\n  gamma:\n    n_ctx: 4096\n    stop: [a, b]\n    cache:\n      mode: fixed\n      \
         bytes: 1024\n",
        &["flash_attention=true"],
    )
    .unwrap();
    assert_eq!(
        Value::Object(accepted.into_object()),
        json!({
            "n_ctx": 4096,
            "stop": ["a", "b"],
            "cache": { "mode": "fixed", "bytes": 1024 },
            "flash_attention": true
        })
    );
    assert_eq!(settings("", &[]), Ok(PackSettings::default()));

    // A refusal names the setting, as it is written, and what is wrong.
    let wrong_type = refused("serving:\n  gamma:\n    n_ctx: many\n", &[]);
    assert!(wrong_type.starts_with("`n_ctx`: "), "{wrong_type}");
    assert!(wrong_type.contains("integer"), "{wrong_type}");
    let too_small = refused("", &["n_ctx=0"]);
    assert!(too_small.starts_with("`n_ctx`: "), "{too_small}");
    let in_a_list = refused("serving:\n  gamma:\n    stop: [a, 2]\n", &[]);
    assert!(in_a_list.starts_with("`stop[1]`: "), "{in_a_list}");

    // A key the pack does not know is refused, not passed on.
    let unknown = refused("", &["threads=4"]);
    assert!(unknown.contains("threads"), "{unknown}");

    // A setting inside an object is checked through the schema's references.
    let nested = refused("serving:\n  gamma:\n    cache:\n      mode: fixed\n", &[]);
    assert!(nested.starts_with("`cache`: "), "{nested}");

    // The operator's overrides are part of what is checked: one may break
    // the package's settings, and one may repair them.
    let package_alone = "serving:\n  gamma:\n    fraction: 0.5\n";
    assert!(settings(package_alone, &[]).is_ok());
    let both = refused(package_alone, &[r#"cache={"mode":"auto"}"#]);
    assert!(!both.is_empty());
    let repaired = [r#"cache={"mode":"auto"}"#, "fraction=null"];
    assert!(settings(package_alone, &repaired).is_ok());
    assert!(settings("serving:\n  gamma:\n    n_ctx: 0\n", &["n_ctx=2048"]).is_ok());
}

#[test]
fn a_refusal_names_a_few_settings_and_counts_the_rest() {
    let gamma = pack("gamma", "cu12", |manifest| {
        manifest["settings_schema"] = json!({
            "type": "object",
            "additionalProperties": { "type": "integer" }
        });
    });
    let overrides: Vec<SettingOverride> = ["a=x", "b=x", "c=x", "d=x", "e=x", "f=x"]
        .iter()
        .map(|text| text.parse().unwrap())
        .collect();
    let error = PackSettings::for_pack(&package(""), &gamma, &overrides).unwrap_err();
    assert!(error.ends_with(" (and 2 more)"), "{error}");
    assert_eq!(error.matches("; ").count(), 3, "{error}");

    let error = PackSettings::for_pack(&package(""), &gamma, &overrides[..4]).unwrap_err();
    assert!(!error.contains("more)"), "{error}");
    for key in ["`a`: ", "`b`: ", "`c`: ", "`d`: "] {
        assert!(error.contains(key), "{error}");
    }
}

#[test]
fn a_settings_schema_that_cannot_be_used_refuses_the_load() {
    let with_schema = |schema: Value| {
        let gamma = pack("gamma", "cu12", |manifest| {
            manifest["settings_schema"] = schema;
        });
        PackSettings::for_pack(&package(""), &gamma, &[])
    };
    let unusable = |schema: Value| {
        let error = with_schema(schema).unwrap_err();
        assert!(
            error.starts_with("the settings schema of backend pack `gamma/cu12` cannot be used: "),
            "{error}"
        );
    };

    // Not a schema.
    unusable(json!({ "type": 5 }));
    // A schema that points outside itself. Nothing is fetched or read for it.
    unusable(json!({ "$ref": "https://schemas.invalid/settings.json" }));
    unusable(json!({ "$ref": "file:///etc/hostname" }));

    // The contract's draft is the one a schema is read in, whatever it
    // declares: `prefixItems` is a keyword of draft 2020-12 only.
    let read_as_2020_12 = pack("gamma", "cu12", |manifest| {
        manifest["settings_schema"] = json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "pair": { "type": "array", "prefixItems": [{ "type": "integer" }] }
            }
        });
    });
    let with_pair = |text: &str| {
        let overrides = [text.parse::<SettingOverride>().unwrap()];
        PackSettings::for_pack(&package(""), &read_as_2020_12, &overrides)
    };
    assert!(with_pair("pair=[1]").is_ok());
    assert!(with_pair(r#"pair=["x"]"#).is_err());
}

#[test]
fn the_engine_s_kv_settings_come_from_their_own_section() {
    use super::kv::kv_serving_for;
    use crate::runtime::memory::{KvLiveResize, KvServing, LiveResize};
    use std::time::Duration;

    // `pack` takes its KV memory from the engine.
    let gamma = pack("gamma", "cu12", |manifest| {
        manifest["aliases"] = json!(["kv"]);
    });
    let read = |metadata: &str, overrides: &[&str]| {
        let overrides: Vec<SettingOverride> =
            overrides.iter().map(|text| text.parse().unwrap()).collect();
        let model = package(metadata);
        let settings = PackSettings::for_pack(&model, &gamma, &overrides).unwrap();
        kv_serving_for(&model, &gamma).map(|kv| (kv, settings))
    };
    let kv_of = |metadata: &str, overrides: &[&str]| read(metadata, overrides).unwrap().0;
    let on = |live_resize: KvLiveResize| KvServing {
        live_resize: LiveResize::On(live_resize),
    };
    let off = KvServing {
        live_resize: LiveResize::Off,
    };

    // `metadata.serving.kv` is the engine's. It is never the settings of a
    // pack, even of one that is called `kv`.
    let (kv, settings) = read(
        "serving:\n  kv:\n    live_resize:\n      maximum_concurrency: 16\n      \
         shrink_idle_seconds: 30\n",
        &[],
    )
    .unwrap();
    assert_eq!(
        kv,
        on(KvLiveResize {
            maximum_concurrency: Some(16),
            shrink_idle: Duration::from_secs(30),
            ..KvLiveResize::default()
        })
    );
    assert!(settings.is_empty());
    assert_eq!(kv_of("", &[]), KvServing::default());
    assert_eq!(kv_of("serving:\n  kv:\n    live_resize: false\n", &[]), off);
    assert_eq!(
        read("serving:\n  kv:\n    live_resize: sometimes\n", &[]).unwrap_err(),
        "metadata.serving.kv.live_resize must be a boolean or an object"
    );

    // Since 0.3.4 the 0.3.2 spellings in the backend's own settings are not
    // the engine's switch: they are the pack's settings like any other, and
    // the pack is given them.
    for (metadata, given) in [
        (
            "serving:\n  gamma:\n    live_resize: true\n",
            json!({ "live_resize": true }),
        ),
        (
            "serving:\n  gamma:\n    kv_cache:\n      mode: auto\n      live_resize: true\n",
            json!({ "kv_cache": { "mode": "auto", "live_resize": true } }),
        ),
    ] {
        let (kv, settings) = read(metadata, &[]).unwrap();
        assert_eq!(kv, KvServing::default(), "{metadata}");
        assert_eq!(Value::Object(settings.into_object()), given, "{metadata}");
    }
    assert_eq!(kv_of("", &["live_resize=true"]), KvServing::default());
    // Beside the engine's switch they change nothing.
    assert_eq!(
        kv_of(
            "serving:\n  kv:\n    live_resize: false\n  gamma:\n    live_resize: true\n",
            &[]
        ),
        off
    );

    // A pack whose schema does not take such a setting refuses a 0.3.2
    // package that has it, and names the setting.
    let strict = pack("gamma", "cu12", |manifest| {
        manifest["settings_schema"] = gamma_settings_schema();
    });
    let model = package("serving:\n  gamma:\n    n_ctx: 512\n    live_resize: true\n");
    let error = PackSettings::for_pack(&model, &strict, &[]).unwrap_err();
    assert!(
        error.starts_with("the settings for backend `gamma` are not valid for pack `gamma/cu12`: "),
        "{error}"
    );
    assert!(error.contains("live_resize"), "{error}");

    // A pack that does not take its KV memory from the engine has no pool to
    // resize: the switch does nothing for it.
    let plain = pack("plain", "cpu", |manifest| {
        on_accelerator(manifest, "cpu");
        manifest["capabilities"]["kv_participation"] = json!(false);
    });
    let model = package("serving:\n  kv:\n    live_resize: true\n");
    let settings = PackSettings::for_pack(&model, &plain, &[]).unwrap();
    assert_eq!(kv_serving_for(&model, &plain), Ok(KvServing::default()));
    assert!(settings.is_empty());

    // One that gets all its device memory from the engine keeps the switch
    // for a model whose memory is that of its runs.
    let governed = pack("governed", "cu12", |manifest| {
        manifest["execution_mode"] = json!("native");
        manifest["adapter_abi"] = json!("kapsl-backend-v1");
        manifest["accelerator_requirements"] = json!({
            "kind": "cuda",
            "execution_providers": ["cuda"],
            "implicit_cpu_fallback": false
        });
        manifest["capabilities"]["governed_device_allocator"] = json!(true);
        manifest["capabilities"]["kv_participation"] = json!(false);
        manifest["memory_behavior"]["device_allocation"] = json!("host");
    });
    let kept = |task: &str, live_resize: bool| {
        let mut model = package(&format!(
            "serving:\n  kv:\n    live_resize: {live_resize}\n"
        ));
        model.task = Some(task.to_string());
        kv_serving_for(&model, &governed).unwrap()
    };
    assert_eq!(kept("embed", true), on(KvLiveResize::default()));
    // Elastic is the default, so a package that turns it off has to be heard.
    assert_eq!(kept("embed", false), off);
    assert_eq!(kept("generate", true), KvServing::default());
}

// --- A backend without a model ---

#[test]
fn a_backend_without_a_model_gets_the_build_of_the_targets_accelerator() {
    use BackendAccelerator::{Cpu, Cuda, TensorRt};

    let build = |profile: &str, accelerator: &str| {
        pack("onnx", profile, |manifest| {
            on_accelerator(manifest, accelerator);
            manifest["aliases"] = json!(["onnxruntime"]);
        })
    };
    let onnx = [
        build("cpu", "cpu"),
        build("cuda12", "cuda"),
        build("tensorrt10", "tensorrt"),
    ];
    let on = |accelerator| match accelerator {
        Cpu => BackendTarget {
            accelerator,
            cuda_version: None,
            driver_version: None,
            ..cuda_host()
        },
        _ => BackendTarget {
            accelerator,
            ..cuda_host()
        },
    };
    let chosen = |packs: &[PackManifest], id: &str, accelerator| {
        selector(on(accelerator))
            .select_backend(packs, id)
            .map(|selection| selection.profile().to_string())
    };
    assert_eq!(chosen(&onnx, "onnx", Cpu), Ok("cpu".to_string()));
    assert_eq!(chosen(&onnx, "onnx", Cuda), Ok("cuda12".to_string()));
    assert_eq!(
        chosen(&onnx, "onnx", TensorRt),
        Ok("tensorrt10".to_string())
    );
    assert_eq!(chosen(&onnx, "onnxruntime", Cuda), Ok("cuda12".to_string()));

    // Without a build for the accelerator, the next build in the target's
    // order.
    assert_eq!(
        chosen(&onnx[..2], "onnx", TensorRt),
        Ok("cuda12".to_string())
    );
    assert_eq!(chosen(&onnx[..1], "onnx", Cuda), Ok("cpu".to_string()));
    let vllm = [pack("vllm", "cu130", |_| {})];
    assert_eq!(chosen(&vllm, "vllm", TensorRt), Ok("cu130".to_string()));
    assert_eq!(
        chosen(&vllm, "vllm", Cpu),
        Err(
            "backend `vllm` has no pack for linux-x86_64 (cpu); rejected: vllm/cu130: \
             accelerator profile cuda does not match cpu"
                .to_string()
        )
    );
    assert_eq!(
        chosen(&onnx, "nobody", Cuda),
        Err("no backend pack has the id or alias `nobody`; the backends are: onnx".to_string())
    );
}
