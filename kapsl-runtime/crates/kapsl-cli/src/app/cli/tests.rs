use std::path::PathBuf;

use clap::Parser;

use super::{Cli, KapslCommand, ServingBackendArg};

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
    assert_eq!(args.preempt_grace_seconds, None);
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
        "--preempt-grace-seconds",
        "45",
        "--reclaim-on-pressure",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.reclaim_idle_floor_seconds, Some(0));
    assert_eq!(args.preempt_grace_seconds, Some(45));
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
    let pack = |id: &str| ServingBackendArg::Pack(id.to_string());
    for (value, expected) in [
        ("llama-cpp", pack("llama-cpp")),
        ("llama_cpp", pack("llama_cpp")),
        ("llama.cpp", pack("llama.cpp")),
        ("onnx", pack("onnx")),
        ("vllm", pack("vllm")),
        ("SGLang", pack("sglang")),
        ("fake-native", pack("fake-native")),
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
    // Which backends exist is the signed index's to say, at install time.
    for value in ["auto", "", "not a backend!", "_leading"] {
        assert!(Cli::try_parse_from(["kapsl", "backend", "install", value]).is_err());
    }
}

#[test]
fn test_build_cli_keeps_the_llama_cpp_name_as_typed() {
    for value in ["llama_cpp", "llama-cpp", "llama.cpp"] {
        let cli = Cli::try_parse_from(["kapsl", "build", "model.gguf", "--serving-backend", value])
            .expect("build CLI");
        let Some(KapslCommand::Build(args)) = cli.command else {
            panic!("expected build command");
        };
        assert_eq!(
            args.serving_backend,
            Some(ServingBackendArg::Pack(value.to_string()))
        );
    }
}

#[test]
fn build_takes_a_placement_and_yes() {
    use kapsl_engine_core::runtime::resources::Placement;

    let cli = Cli::try_parse_from(["kapsl", "build", "model.gguf", "--placement", "process"])
        .expect("build CLI");
    let Some(KapslCommand::Build(args)) = cli.command else {
        panic!("expected build command");
    };
    assert_eq!(args.placement, Some(Placement::Process));
    assert!(!args.yes);

    for yes in ["--yes", "-y"] {
        let cli = Cli::try_parse_from(["kapsl", "build", yes]).expect("build CLI");
        let Some(KapslCommand::Build(args)) = cli.command else {
            panic!("expected build command");
        };
        assert!(args.yes);
        assert_eq!(args.context, None);
        assert_eq!(args.placement, None);
    }

    let error = Cli::try_parse_from(["kapsl", "build", "model.gguf", "--placement", "vm"])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("`vm` is not a placement: expected `native`, `process` or `container`"),
        "{error}"
    );
}

#[test]
fn run_takes_yes_to_ask_nothing() {
    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert!(!args.yes, "a run at a terminal asks by default");

    for yes in ["--yes", "-y"] {
        let cli = Cli::try_parse_from(["kapsl", "run", yes]).unwrap();
        let Some(KapslCommand::Run(args)) = cli.command else {
            panic!("expected run command");
        };
        assert!(args.yes);
        assert!(args.input.is_empty());

        // `kapsl` without a subcommand runs too, and the runtime reads the
        // command line again without `run`.
        let cli = Cli::try_parse_from(["kapsl", yes, "--model", "a.aimod"]).unwrap();
        assert!(cli.command.is_none());
        assert!(cli.run.yes);
        assert_eq!(cli.run.model, [PathBuf::from("a.aimod")]);
        let argv: Vec<String> = ["kapsl", "run", "a.aimod", yes]
            .map(str::to_string)
            .to_vec();
        let (args, _) =
            super::parse_runtime_args_and_matches(&super::runtime_argv_from_invocation(&argv))
                .unwrap();
        assert!(args.yes);
        assert_eq!(args.input, [PathBuf::from("a.aimod")]);
    }
}

#[test]
fn yes_is_taken_before_any_command() {
    for yes in ["--yes", "-y"] {
        // `kapsl --yes build`: the build asks nothing.
        let cli = Cli::try_parse_from(["kapsl", yes, "build", "model.gguf"]).unwrap();
        let Some(KapslCommand::Build(args)) = cli.into_command() else {
            panic!("expected build command");
        };
        assert!(args.yes);
        assert_eq!(args.context, Some(PathBuf::from("model.gguf")));

        // `kapsl --yes run`: the runtime reads the command line again without
        // `run`, --yes with it.
        for model in [&["a.aimod"][..], &["--model", "a.aimod"]] {
            let mut argv = vec!["kapsl".to_string(), yes.to_string(), "run".to_string()];
            argv.extend(model.iter().map(|word| word.to_string()));
            let cli = Cli::try_parse_from(&argv).unwrap();
            assert!(matches!(cli.command, Some(KapslCommand::Run(_))));
            let runtime_argv = super::runtime_argv_from_invocation(&argv);
            assert_eq!(runtime_argv[..2], ["kapsl", yes]);
            let (args, _) = super::parse_runtime_args_and_matches(&runtime_argv).unwrap();
            assert!(args.yes);
            assert_eq!(
                args.model.iter().chain(&args.input).collect::<Vec<_>>(),
                [&PathBuf::from("a.aimod")]
            );
        }

        // `kapsl --yes` alone starts the runtime, asking nothing.
        let cli = Cli::try_parse_from(["kapsl", yes]).unwrap();
        assert!(cli.command.is_none());
        assert!(cli.run.yes);
        let argv = ["kapsl", yes].map(str::to_string);
        let (args, _) =
            super::parse_runtime_args_and_matches(&super::runtime_argv_from_invocation(&argv))
                .unwrap();
        assert!(args.yes);
        assert!(args.input.is_empty() && args.model.is_empty());

        // `kapsl --yes show` and `kapsl --yes try` do not ask which model:
        // with several loaded and none named, they name them and stop.
        let cli = Cli::try_parse_from(["kapsl", yes, "show"]).unwrap();
        let Some(KapslCommand::Show(args)) = cli.into_command() else {
            panic!("expected show command");
        };
        assert!(args.yes);
        assert_eq!(args.model, None);
        let cli = Cli::try_parse_from(["kapsl", yes, "try", "bge", "a cat"]).unwrap();
        let Some(KapslCommand::Try(args)) = cli.into_command() else {
            panic!("expected try command");
        };
        assert!(args.yes);
        assert_eq!(args.model.as_deref(), Some("bge"));
        assert_eq!(args.inputs, vec!["a cat"]);

        // The other commands take it too, and the help still shows, as the
        // engine images start with `kapsl --yes --help`.
        let cli = Cli::try_parse_from(["kapsl", yes, "list", "--json"]).unwrap();
        assert!(matches!(cli.into_command(), Some(KapslCommand::List(_))));
        let help = Cli::try_parse_from(["kapsl", yes, "--help"]).unwrap_err();
        assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
    }

    // Without it, a build at a terminal asks, and so do `show` and `try`
    // without a model; a model named `run` after the command is a model.
    let cli = Cli::try_parse_from(["kapsl", "build", "model.gguf"]).unwrap();
    let Some(KapslCommand::Build(args)) = cli.into_command() else {
        panic!("expected build command");
    };
    assert!(!args.yes);
    let cli = Cli::try_parse_from(["kapsl", "show"]).unwrap();
    let Some(KapslCommand::Show(args)) = cli.into_command() else {
        panic!("expected show command");
    };
    assert!(!args.yes);
    let cli = Cli::try_parse_from(["kapsl", "try"]).unwrap();
    let Some(KapslCommand::Try(args)) = cli.into_command() else {
        panic!("expected try command");
    };
    assert!(!args.yes);
    let argv = ["kapsl", "run", "--yes", "run"].map(str::to_string);
    assert_eq!(
        super::runtime_argv_from_invocation(&argv),
        ["kapsl", "--yes", "run"]
    );
}

#[test]
fn run_and_add_model_take_a_serving_backend_for_the_load() {
    let cli =
        Cli::try_parse_from(["kapsl", "run", "a.aimod", "--serving-backend", "vllm"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(
        args.serving_backend,
        Some(ServingBackendArg::Pack("vllm".to_string()))
    );

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.serving_backend, None);
    assert!(args.pack_setting.is_empty());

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
    assert_eq!(body["serving_backend"], "llama-cpp");
    assert_eq!(body["model_path"], "/models/llm.aimod");

    let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "llm.aimod"]).unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert!(body.get("serving_backend").is_none());
    assert!(body.get("pack_settings").is_none());
}

#[test]
fn run_and_add_model_take_a_placement_for_the_load() {
    use kapsl_engine_core::runtime::resources::Placement;

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod", "--placement", "process"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.placement, Some(Placement::Process));

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.placement, None);

    let error = Cli::try_parse_from(["kapsl", "run", "a.aimod", "--placement", "vm"])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("`vm` is not a placement: expected `native`, `process` or `container`"),
        "{error}"
    );

    let cli = Cli::try_parse_from([
        "kapsl",
        "add-model",
        "--model",
        "llm.aimod",
        "--placement",
        "container",
    ])
    .unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert_eq!(body["placement"], "container");

    let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "llm.aimod"]).unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert!(body.get("placement").is_none());
}

#[test]
fn run_and_add_model_take_a_maximum_queue_wait() {
    use std::time::Duration;

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod", "--max-queue-wait-seconds", "2.5"])
        .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(
        args.max_queue_wait_seconds,
        Some(Duration::from_millis(2500))
    );

    let cli = Cli::try_parse_from(["kapsl", "run", "a.aimod"]).unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(args.max_queue_wait_seconds, None);

    for wrong in ["-1", "soon", "NaN"] {
        let flag = format!("--max-queue-wait-seconds={wrong}");
        let error = Cli::try_parse_from(["kapsl", "run", "a.aimod", flag.as_str()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("a number of seconds, 0 or more"),
            "{wrong}: {error}"
        );
    }

    let cli = Cli::try_parse_from([
        "kapsl",
        "add-model",
        "--model",
        "llm.aimod",
        "--max-queue-wait-seconds",
        "10",
    ])
    .unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert_eq!(body["max_queue_wait_seconds"], 10.0);

    let cli = Cli::try_parse_from(["kapsl", "add-model", "--model", "llm.aimod"]).unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/llm.aimod"));
    assert!(body.get("max_queue_wait_seconds").is_none());
}

/// Any backend can be asked for by the id of its pack, with settings for
/// that pack. The engine does not know the ids: a pack manifest declares
/// them.
#[test]
fn run_and_add_model_take_a_backend_pack_and_its_settings() {
    use kapsl_engine_core::runtime::model::SettingOverride;

    let cli = Cli::try_parse_from([
        "kapsl",
        "run",
        "a.aimod",
        "--serving-backend",
        "Fake-Native",
        "--pack-setting",
        "stream_chunks=2",
        "--pack-setting",
        "label=echo",
    ])
    .unwrap();
    let Some(KapslCommand::Run(args)) = cli.command else {
        panic!("expected run command");
    };
    assert_eq!(
        args.serving_backend,
        Some(ServingBackendArg::Pack("fake-native".to_string()))
    );
    assert_eq!(
        args.pack_setting,
        vec![
            SettingOverride {
                key: "stream_chunks".to_string(),
                value: serde_json::json!(2),
            },
            SettingOverride {
                key: "label".to_string(),
                value: serde_json::json!("echo"),
            },
        ]
    );

    let cli = Cli::try_parse_from([
        "kapsl",
        "add-model",
        "--model",
        "echo.aimod",
        "--serving-backend",
        "fake-managed",
        "--pack-setting",
        "stream_chunks=2",
        "--pack-setting",
        "chunk_delay_ms=null",
        "--pack-setting",
        "stream_chunks=3",
    ])
    .unwrap();
    let Some(KapslCommand::AddModel(args)) = cli.command else {
        panic!("expected add-model command");
    };
    let body = args.start_request(std::path::Path::new("/models/echo.aimod"));
    assert_eq!(body["serving_backend"], "fake-managed");
    assert_eq!(
        body["pack_settings"],
        serde_json::json!({"stream_chunks": 3, "chunk_delay_ms": null})
    );

    for arguments in [
        [
            "kapsl",
            "run",
            "a.aimod",
            "--serving-backend",
            "not a backend!",
        ],
        ["kapsl", "run", "a.aimod", "--pack-setting", "no-value"],
    ] {
        assert!(Cli::try_parse_from(arguments).is_err(), "{arguments:?}");
    }
}

#[test]
fn backend_plan_and_ensure_take_the_serving_backend_a_load_would_ask_for() {
    use kapsl_backend_host::{BackendEnsureRequest, BackendPlanRequest};
    use kapsl_engine_core::runtime::model::BackendRequest;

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
    assert_eq!(
        request.serving_backend,
        Some(BackendRequest::Pack("sglang".to_string()))
    );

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
    assert_eq!(
        request.serving_backend,
        Some(BackendRequest::Pack("vllm".to_string()))
    );

    let cli = Cli::try_parse_from(["kapsl", "backend", "ensure", "a.aimod"]).unwrap();
    let Some(KapslCommand::Backend(args)) = cli.command else {
        panic!("expected backend command");
    };
    let crate::app::cli::BackendSubcommand::Ensure(args) = args.command else {
        panic!("expected backend ensure");
    };
    assert_eq!(BackendEnsureRequest::from(args).serving_backend, None);
}
