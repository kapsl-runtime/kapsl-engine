//! Settings parsed from a manifest: the KV cache policy, live resize,
//! eager mode and the startup timeout.

use crate::runtime::managed::{
    ManagedVllmKvCachePolicy, ManagedVllmLiveResizeSettings, ManagedVllmSettings,
    DEFAULT_COMPILED_STARTUP_TIMEOUT, DEFAULT_STARTUP_TIMEOUT,
};
use kapsl_core::loader::Manifest;
use std::time::Duration;

fn settings_from_metadata(metadata: &str) -> Result<ManagedVllmSettings, String> {
    let metadata = serde_yaml::from_str(metadata).expect("test metadata YAML");
    ManagedVllmSettings::from_manifest(&Manifest {
        project_name: "test".to_string(),
        framework: "safetensors".to_string(),
        version: "1".to_string(),
        created_at: "now".to_string(),
        model_file: "model.safetensors".to_string(),
        format: Some("safetensors".to_string()),
        model_type: Some("causal-lm".to_string()),
        task: Some("generate".to_string()),
        metadata: Some(metadata),
        hardware_requirements: Default::default(),
        cron_jobs: Vec::new(),
    })
}

#[test]
fn kv_policy_defaults_to_exact_auto_sizing() {
    let settings = settings_from_metadata("{}\n").unwrap();

    assert_eq!(
        settings.kv_cache_policy,
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: None,
            headroom_percent: 20,
            min_bytes: None,
            max_bytes: None,
            strict: false,
        }
    );
    assert!(settings.validate_launch_policy().is_ok());
}

#[test]
fn memory_mode_override_is_explicit_and_never_reinterprets_authored_legacy() {
    let mut settings = ManagedVllmSettings {
        gpu_memory_utilization: 0.5,
        kv_cache_policy: ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(8),
            headroom_percent: 20,
            min_bytes: None,
            max_bytes: None,
            strict: false,
        },
        live_resize: None,
        legacy_top_level_fraction_authored: false,
        max_model_len: 1024,
        startup_timeout: Duration::from_secs(300),
        enforce_eager: true,
    };
    settings
        .apply_memory_mode_override(Some("legacy-fraction"))
        .unwrap();
    assert_eq!(
        settings.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.5
        }
    );
    assert!(settings.apply_memory_mode_override(Some("exact")).is_err());
    assert!(settings
        .apply_memory_mode_override(Some("unexpected"))
        .is_err());
}

#[test]
fn kv_policy_parses_auto_fixed_and_both_legacy_forms() {
    let auto = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 16
      headroom_percent: 25
      min_bytes: 268435456
      max_bytes: 2147483648
      strict: true
"#,
    )
    .unwrap();
    assert_eq!(
        auto.kv_cache_policy,
        ManagedVllmKvCachePolicy::Auto {
            target_concurrency: Some(16),
            headroom_percent: 25,
            min_bytes: Some(268_435_456),
            max_bytes: Some(2_147_483_648),
            strict: true,
        }
    );
    assert!(auto.validate_launch_policy().is_ok());

    let fixed = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
      bytes: 536870912
"#,
    )
    .unwrap();
    assert_eq!(
        fixed.kv_cache_policy,
        ManagedVllmKvCachePolicy::Fixed { bytes: 536_870_912 }
    );
    assert!(fixed.validate_launch_policy().is_ok());

    let explicit_legacy = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: legacy_fraction
      gpu_memory_utilization: 0.4
"#,
    )
    .unwrap();
    assert_eq!(explicit_legacy.gpu_memory_utilization, 0.4);
    assert!(!explicit_legacy.legacy_top_level_fraction_authored);
    assert!(explicit_legacy.validate_launch_policy().is_ok());
    assert_eq!(
        explicit_legacy.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.4,
        }
    );

    let migrated_legacy = settings_from_metadata(
        r#"
serving:
  vllm:
    gpu_memory_utilization: 0.3
"#,
    )
    .unwrap();
    assert_eq!(migrated_legacy.gpu_memory_utilization, 0.3);
    assert!(migrated_legacy.legacy_top_level_fraction_authored);
    assert_eq!(
        migrated_legacy.kv_cache_policy,
        ManagedVllmKvCachePolicy::LegacyFraction {
            gpu_memory_utilization: 0.3,
        }
    );
}

#[test]
fn live_resize_policy_parses_bounded_thresholds_and_requires_auto_mode() {
    let settings = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 4
      live_resize:
        maximum_concurrency: 16
        grow_utilization_percent: 75
        shrink_utilization_percent: 20
        shrink_idle_seconds: 45
"#,
    )
    .unwrap();
    assert_eq!(
        settings.live_resize,
        Some(ManagedVllmLiveResizeSettings {
            maximum_concurrency: 16,
            grow_utilization_percent: 75,
            shrink_utilization_percent: 20,
            shrink_idle: Duration::from_secs(45),
        })
    );
    settings.validate_launch_policy().unwrap();

    let disabled = settings_from_metadata(
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        enabled: false
"#,
    )
    .unwrap();
    assert!(disabled.live_resize.is_none());

    for metadata in [
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize: {}
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      target_concurrency: 8
      live_resize:
        maximum_concurrency: 4
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        maximum_concurrency: 8
        grow_utilization_percent: 25
        shrink_utilization_percent: 25
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      live_resize:
        enabled: false
        maximum_concurrency: 8
"#,
    ] {
        let result = settings_from_metadata(metadata)
            .and_then(|settings| settings.validate_launch_policy().map(|_| settings));
        assert!(
            result.is_err(),
            "live resize metadata should fail: {metadata}"
        );
    }
}

#[test]
fn kv_policy_rejects_cross_mode_and_legacy_conflicts() {
    let conflicts = [
        r#"
serving:
  vllm:
    gpu_memory_utilization: 0.5
    kv_cache:
      mode: auto
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: auto
      bytes: 1024
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
      bytes: 1024
      target_concurrency: 2
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: legacy_fraction
      min_bytes: 1024
"#,
    ];
    for metadata in conflicts {
        assert!(
            settings_from_metadata(metadata)
                .unwrap_err()
                .contains("conflict"),
            "metadata should be rejected as conflicting: {metadata}"
        );
    }
}

#[test]
fn kv_policy_rejects_missing_invalid_and_unknown_modes() {
    let invalid = [
        r#"
serving:
  vllm:
    kv_cache: auto
"#,
        r#"
serving:
  vllm:
    kv_cache: {}
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: elastic
"#,
        r#"
serving:
  vllm:
    kv_cache:
      mode: fixed
"#,
    ];
    for metadata in invalid {
        assert!(settings_from_metadata(metadata).is_err(), "{metadata}");
    }
}

#[test]
fn kv_policy_validates_numeric_bounds_and_strict_type() {
    let invalid = [
        ("target_concurrency: 0", "target_concurrency"),
        ("headroom_percent: 101", "headroom_percent"),
        ("min_bytes: 0", "min_bytes"),
        ("max_bytes: 0", "max_bytes"),
        ("min_bytes: 20\n      max_bytes: 10", "must not exceed"),
        ("strict: 'yes'", "strict"),
    ];
    for (fields, expected) in invalid {
        let metadata = format!(
            "serving:\n  vllm:\n    kv_cache:\n      mode: auto\n      {}\n",
            fields
        );
        let error = settings_from_metadata(&metadata).unwrap_err();
        assert!(error.contains(expected), "unexpected error: {error}");
    }

    for value in ["0", "-1"] {
        let metadata =
            format!("serving:\n  vllm:\n    kv_cache:\n      mode: fixed\n      bytes: {value}\n");
        assert!(settings_from_metadata(&metadata).is_err());
    }
    for value in ["0.09", "0.91", ".nan"] {
        let metadata = format!(
                "serving:\n  vllm:\n    kv_cache:\n      mode: legacy_fraction\n      gpu_memory_utilization: {value}\n"
            );
        assert!(settings_from_metadata(&metadata).is_err());
    }
}

#[test]
fn enforce_eager_parses_as_an_optional_boolean() {
    let settings = |vllm: &str| {
        settings_from_metadata(&format!(
            "
serving:
  vllm:
    {vllm}
"
        ))
    };

    assert!(!settings("max_model_len: 1024").unwrap().enforce_eager);
    assert!(settings("enforce_eager: true").unwrap().enforce_eager);
    assert!(!settings("enforce_eager: false").unwrap().enforce_eager);
    assert!(settings("enforce_eager: 0")
        .unwrap_err()
        .contains("enforce_eager must be a boolean"));
}

#[test]
fn compiled_launches_get_the_longer_default_startup_timeout() {
    let settings = |vllm: &str| {
        settings_from_metadata(&format!(
            "
serving:
  vllm:
    {vllm}
"
        ))
        .unwrap()
    };

    assert_eq!(
        settings("max_model_len: 1024").startup_timeout,
        DEFAULT_COMPILED_STARTUP_TIMEOUT
    );
    assert_eq!(
        settings("enforce_eager: true").startup_timeout,
        DEFAULT_STARTUP_TIMEOUT
    );
    assert_eq!(
        settings("enforce_eager: false").startup_timeout,
        DEFAULT_COMPILED_STARTUP_TIMEOUT
    );
    // An authored timeout wins in either mode, whatever the key order.
    assert_eq!(
        settings("startup_timeout_seconds: 120\n    enforce_eager: true").startup_timeout,
        Duration::from_secs(120)
    );
    assert_eq!(
        settings("enforce_eager: false\n    startup_timeout_seconds: 90").startup_timeout,
        Duration::from_secs(90)
    );
}
