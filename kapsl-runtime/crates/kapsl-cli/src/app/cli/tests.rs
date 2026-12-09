use std::path::PathBuf;

use clap::Parser;

use super::{
    Cli, InstallableBackendArg, KapslCommand, ProviderCommandArgs, ProviderInstallCommandArgs,
    ProviderPackageArg, ProviderSubcommand, ServingBackendArg,
};

#[test]
fn run_accepts_positional_and_backward_compatible_model_paths() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "run",
        "online.aimod",
        "offline.kapsl-bundle",
        "--model",
        "legacy.aimod",
        "--offline",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(
        args.input,
        [
            PathBuf::from("online.aimod"),
            PathBuf::from("offline.kapsl-bundle")
        ]
    );
    assert_eq!(args.model, [PathBuf::from("legacy.aimod")]);
    assert!(args.offline);
    assert_eq!(args.idle_unload_seconds, None, "idle unload is opt-in");
    assert!(args.idle_unload_model.is_empty());
    assert!(!args.idle_reload, "idle reload is opt-in");
    assert!(
        !args.fail_fast,
        "a failed startup model does not stop the others by default"
    );
    assert_eq!(args.reclaim_idle_floor_seconds, None);
    assert!(!args.reclaim_on_pressure, "pressure reclaim is opt-in");
}

#[test]
fn run_accepts_memory_reclaim_settings() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "run",
        "llm.aimod",
        "--reclaim-idle-floor-seconds",
        "0",
        "--reclaim-on-pressure",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.reclaim_idle_floor_seconds, Some(0));
    assert!(args.reclaim_on_pressure);
}

#[test]
fn run_accepts_fail_fast() {
    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod", "b.aimod", "--fail-fast"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert!(args.fail_fast);
}

#[test]
fn run_accepts_per_model_idle_timeouts_and_idle_reload() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "run",
        "embed.aimod",
        "llm.aimod",
        "--idle-unload-seconds",
        "600",
        "--idle-unload-model",
        "0=0",
        "--idle-unload-model",
        "1=120",
        "--idle-reload",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.idle_unload_seconds, Some(600));
    assert_eq!(args.idle_unload_model, ["0=0", "1=120"]);
    assert!(args.idle_reload);
}

#[test]
fn add_model_accepts_its_own_idle_timeout() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "add-model",
        "--model",
        "llm.aimod",
        "--idle-unload-seconds",
        "300",
    ])
    .unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    assert_eq!(args.idle_unload_seconds, Some(300));

    let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "llm.aimod"]).unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    assert_eq!(args.idle_unload_seconds, None);
}

#[test]
fn run_accepts_an_idle_unload_timeout() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "run",
        "model.aimod",
        "--idle-unload-seconds",
        "600",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.idle_unload_seconds, Some(600));
    assert!(Cli::try_parse_from(["kapsl", "run", "--idle-unload-seconds", "10m"]).is_err());
}

#[test]
fn run_leaves_shm_size_unset_so_the_environment_can_supply_it() {
    let cli = Cli::try_parse_from(["kapsl", "run", "model.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.shm_size_mb, None);

    let cli = Cli::try_parse_from(["kapsl", "run", "model.aimod", "--shm-size-mb", "64"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.shm_size_mb, Some(64));
}

#[cfg(feature = "mcp-server")]
#[test]
fn run_accepts_mcp_listener_configuration() {
    let cli = Cli::try_parse_from(["kapsl", "run", "model.aimod", "--mcp-port", "9097"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.mcp_port, Some(9097));
}

#[test]
fn bundle_accepts_multiple_models_and_cross_target() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "bundle",
        "model-a.aimod",
        "model-b.aimod",
        "--target",
        "linux-x86_64-cuda",
        "--backend-artifacts-dir",
        "signed-backends",
        "--output",
        "production.kapsl-bundle",
    ])
    .unwrap();
    let Some(KapslCommand::Bundle(args)) = cli.command else {
        panic!("expected bundle command");
    };
    assert_eq!(args.model.len(), 2);
    assert_eq!(args.target.as_deref(), Some("linux-x86_64-cuda"));
    assert_eq!(
        args.backend_artifacts_dir,
        Some(PathBuf::from("signed-backends"))
    );
    assert_eq!(args.output, PathBuf::from("production.kapsl-bundle"));
}

#[test]
fn backend_ensure_accepts_explicit_target() {
    let cli = Cli::try_parse_from([
        "kapsl",
        "backend",
        "ensure",
        "model.aimod",
        "--target",
        "linux-x86_64-cuda",
    ])
    .unwrap();
    let Some(KapslCommand::Backend(args)) = cli.command else {
        panic!("expected backend command");
    };
    let crate::app::cli::BackendSubcommand::Ensure(args) = args.command else {
        panic!("expected backend ensure");
    };
    assert_eq!(args.target.as_deref(), Some("linux-x86_64-cuda"));
}

#[test]
fn backend_ensure_target_is_optional() {
    let cli = Cli::try_parse_from(["kapsl", "backend", "ensure", "model.aimod"]).unwrap();
    let Some(KapslCommand::Backend(args)) = cli.command else {
        panic!("expected backend command");
    };
    let crate::app::cli::BackendSubcommand::Ensure(args) = args.command else {
        panic!("expected backend ensure");
    };
    assert_eq!(args.target, None);
}

#[test]
fn backend_install_accepts_each_backend_and_a_target() {
    for (value, expected) in [
        ("llama-cpp", InstallableBackendArg::LlamaCpp),
        ("llama_cpp", InstallableBackendArg::LlamaCpp),
        ("llama.cpp", InstallableBackendArg::LlamaCpp),
        ("onnx", InstallableBackendArg::Onnx),
        ("vllm", InstallableBackendArg::Vllm),
        ("sglang", InstallableBackendArg::Sglang),
    ] {
        let cli = Cli::try_parse_from([
            "kapsl",
            "backend",
            "install",
            value,
            "--target",
            "linux-x86_64-cuda",
            "--offline",
        ])
        .unwrap();
        let Some(KapslCommand::Backend(args)) = cli.command else {
            panic!("expected backend command");
        };
        let crate::app::cli::BackendSubcommand::Install(args) = args.command else {
            panic!("expected backend install");
        };
        assert_eq!(args.backend, expected);
        assert_eq!(args.target.as_deref(), Some("linux-x86_64-cuda"));
        assert!(args.offline);
    }
}

#[test]
fn backend_install_refuses_names_that_are_not_one_backend() {
    for value in ["auto", "triton", "all"] {
        assert!(Cli::try_parse_from(["kapsl", "backend", "install", value]).is_err());
    }
}

#[test]
fn test_build_cli_accepts_canonical_and_friendly_llama_cpp_names() {
    for value in ["llama_cpp", "llama-cpp", "llama.cpp"] {
        let cli = Cli::try_parse_from(["kapsl", "build", "model.gguf", "--serving-backend", value])
            .expect("build CLI");
        let Some(KapslCommand::Build(args)) = cli.command else {
            panic!("expected build command");
        };
        assert_eq!(args.serving_backend, Some(ServingBackendArg::LlamaCpp));
    }
}

#[test]
fn provider_install_command_uses_friendly_names() {
    let cli = Cli::try_parse_from(["kapsl", "provider", "install", "cuda12"])
        .expect("parse CUDA provider install");
    assert!(matches!(
        cli.command,
        Some(KapslCommand::Provider(ProviderCommandArgs {
            command: ProviderSubcommand::Install(ProviderInstallCommandArgs {
                provider: ProviderPackageArg::Cuda12,
                ..
            })
        }))
    ));

    let cli = Cli::try_parse_from(["kapsl", "provider", "install", "tensorrt"])
        .expect("parse TensorRT provider alias");
    assert!(matches!(
        cli.command,
        Some(KapslCommand::Provider(ProviderCommandArgs {
            command: ProviderSubcommand::Install(ProviderInstallCommandArgs {
                provider: ProviderPackageArg::TensorRt10,
                ..
            })
        }))
    ));
}

#[test]
fn run_and_add_model_take_a_serving_backend_for_the_load() {
    let cli =
        Cli::try_parse_from(["kapsl", "run", "a.aimod", "--serving-backend", "vllm"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.serving_backend, Some(ServingBackendArg::Vllm));

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.serving_backend, None);

    let cli = Cli::try_parse_from([
        "kapsl",
        "add-model",
        "--model",
        "llm.aimod",
        "--serving-backend",
        "llama-cpp",
    ])
    .unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert_eq!(body["serving_backend"], "llama_cpp");
    assert_eq!(body["model_path"], "/models/llm.aimod");

    let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "llm.aimod"]).unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert!(body.get("serving_backend").is_none());
}

#[test]
fn backend_plan_and_ensure_take_the_serving_backend_a_load_would_ask_for() {
    use kapsl_backend_host::{BackendEnsureRequest, BackendPlanRequest};
    use kapsl_engine_core::runtime::model::ServingBackendPolicy;

    let cli = Cli::try_parse_from([
        "kapsl",
        "backend-plan",
        "model.aimod",
        "--serving-backend",
        "sglang",
    ])
    .unwrap();
    let Some(KapslCommand::BackendPlan(args)) = cli.command else {
        panic!("expected backend-plan command");
    };
    let request = BackendPlanRequest::from(args);
    assert_eq!(request.serving_backend, Some(ServingBackendPolicy::Sglang));

    let cli = Cli::try_parse_from([
        "kapsl",
        "backend",
        "ensure",
        "a.aimod",
        "b.aimod",
        "--serving-backend",
        "vllm",
    ])
    .unwrap();
    let Some(KapslCommand::Backend(args)) = cli.command else {
        panic!("expected backend command");
    };
    let crate::app::cli::BackendSubcommand::Ensure(args) = args.command else {
        panic!("expected backend ensure");
    };
    let request = BackendEnsureRequest::from(args);
    assert_eq!(request.serving_backend, Some(ServingBackendPolicy::Vllm));

    let cli = Cli::try_parse_from(["kapsl", "backend", "ensure", "a.aimod"]).unwrap();
    let Some(KapslCommand::Backend(args)) = cli.command else {
        panic!("expected backend command");
    };
    let crate::app::cli::BackendSubcommand::Ensure(args) = args.command else {
        panic!("expected backend ensure");
    };
    assert_eq!(BackendEnsureRequest::from(args).serving_backend, None);
}
