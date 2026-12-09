//! Client side of `kapsl backend`, `kapsl provider` and `kapsl bundle`: the
//! pack host does the work and reports what it did; this module words it.
//!
//! On a terminal the results get markers, sizes and summaries. Piped or
//! redirected, every command prints the lines it always printed, so scripts
//! keep working; `kapsl backend list --json` prints the entries as they are.

use crate::app::cli::format::format_file_size;
use crate::app::cli::{
    BackendCommandArgs, BackendSubcommand, BundleCommandArgs, ProviderCommandArgs,
    ProviderSubcommand,
};
use crate::DynError;
use kapsl_backend_host::{
    ensure_backends, install_backend, install_provider, list_backends, prune_backends,
    write_bundle, BackendCacheEntry, BundleSummary, EnsuredBackend, PackConstraints,
    ProviderInstallEvent, ProviderInstallRequest, ProviderPackage, PruneSummary,
};
use kapsl_terminal::{Align, Cell, Output, Style, Table};

pub(crate) fn execute_backend_command(args: BackendCommandArgs) -> Result<(), DynError> {
    let output = Output::for_stdout();
    match args.command {
        BackendSubcommand::Ensure(args) => {
            ensure_backends(args.into(), |outcome| {
                print!("{}", render_ensured(&outcome, &output))
            })?;
        }
        BackendSubcommand::Install(args) => {
            print!(
                "{}",
                render_ensured(&install_backend(args.into())?, &output)
            );
        }
        BackendSubcommand::List(args) => {
            let entries = list_backends()?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else {
                print!("{}", render_backend_list(&entries, &output));
            }
        }
        BackendSubcommand::Prune(args) => {
            print!("{}", render_pruned(prune_backends(args.into())?, &output));
        }
    }
    Ok(())
}

pub(crate) fn execute_provider_command(args: ProviderCommandArgs) -> Result<(), DynError> {
    let output = Output::for_stdout();
    match args.command {
        ProviderSubcommand::Install(args) => {
            let request: ProviderInstallRequest = args.into();
            let provider = request.provider;
            install_provider(request, |event| {
                print!("{}", render_provider_event(&event, &output))
            })?;
            print!("{}", render_provider_done(provider, &output));
        }
    }
    Ok(())
}

pub(crate) fn execute_bundle_command(args: BundleCommandArgs) -> Result<(), DynError> {
    let summary = write_bundle(args.into())?;
    print!("{}", render_bundle(&summary, &Output::for_stdout()));
    Ok(())
}

/// One result line: `  ✓  subject  detail`, the detail dimmed.
fn done_line(output: &Output, subject: &str, detail: &str) -> String {
    let a = &output.ansi;
    if detail.is_empty() {
        format!("  {}  {}\n", a.green("✓"), subject)
    } else {
        format!("  {}  {}  {}\n", a.green("✓"), subject, a.dim(detail))
    }
}

/// `accelerator=cuda minimum_cuda=12.0 minimum_driver=none`, for comparing a
/// pack with the host it will run on.
fn constraints_text(constraints: &PackConstraints) -> String {
    format!(
        "accelerator={} minimum_cuda={} minimum_driver={}",
        constraints.accelerator,
        constraints.minimum_cuda.as_deref().unwrap_or("none"),
        constraints.minimum_driver.as_deref().unwrap_or("none"),
    )
}

/// The line(s) for one model's backend, printed as soon as it is ensured.
fn render_ensured(outcome: &EnsuredBackend, output: &Output) -> String {
    let a = &output.ansi;
    let mut text = String::new();
    match outcome {
        EnsuredBackend::Pack {
            backend,
            profile,
            path,
            selection_reason,
            constraints,
        } => {
            if output.decorated {
                let reason = selection_reason
                    .as_deref()
                    .map(|reason| format!("  {}", a.dim(&format!("({reason})"))))
                    .unwrap_or_default();
                text.push_str(&format!(
                    "  {}  {}  {}{}\n",
                    a.green("✓"),
                    a.bold(&format!("{backend}/{profile}")),
                    a.teal(&path.display().to_string()),
                    reason
                ));
                if let Some(constraints) = constraints {
                    text.push_str(&format!(
                        "     {}\n",
                        a.dim(&format!("constraints: {}", constraints_text(constraints)))
                    ));
                }
            } else {
                text.push_str(&format!(
                    "Ensured backend {backend}/{profile} at {}",
                    path.display()
                ));
                if let Some(reason) = selection_reason {
                    text.push_str(&format!(" ({reason})"));
                }
                text.push('\n');
                if let Some(constraints) = constraints {
                    text.push_str(&format!(
                        "  constraints: {}\n",
                        constraints_text(constraints)
                    ));
                }
            }
        }
        EnsuredBackend::EmbeddedOnnx { model, reason } => {
            if output.decorated {
                text.push_str(&done_line(
                    output,
                    &format!("{}  uses the embedded ORT rollback", a.bold(model)),
                    &format!("({reason})"),
                ));
            } else {
                text.push_str(&format!(
                    "{model} uses the embedded ORT rollback ({reason})\n"
                ));
            }
        }
        EnsuredBackend::InProcess { model, backend } => {
            if output.decorated {
                text.push_str(&done_line(
                    output,
                    &format!("{}  uses the in-process {backend} backend", a.bold(model)),
                    "(no pack needed)",
                ));
            } else {
                text.push_str(&format!(
                    "{model} uses the in-process {backend} backend; no lazy pack is required by this runtime build\n"
                ));
            }
        }
    }
    text
}

fn render_backend_list(entries: &[BackendCacheEntry], output: &Output) -> String {
    let a = &output.ansi;
    if !output.decorated {
        if entries.is_empty() {
            return "No backend packs are installed.\n".to_string();
        }
        let mut text =
            String::from("RUNTIME\tBACKEND\tPROFILE\tVERSION\tMODE\tSIZE\tSTATUS\tPATH\n");
        for entry in entries {
            text.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                entry.runtime_version,
                entry.backend,
                entry.profile,
                entry.pack_version,
                entry.execution_mode,
                entry.installed_bytes,
                if entry.valid { "valid" } else { "invalid" },
                entry.path.display()
            ));
        }
        return text;
    }

    let mut text = format!("\n  {}\n\n", a.teal("▌ Backend packs"));
    if entries.is_empty() {
        text.push_str(&format!(
            "  {}\n\n",
            a.dim("No backend packs are installed.")
        ));
        return text;
    }
    let mut table = Table::new([
        ("RUNTIME", Align::Left),
        ("BACKEND", Align::Left),
        ("PROFILE", Align::Left),
        ("VERSION", Align::Left),
        ("MODE", Align::Left),
        ("SIZE", Align::Right),
        ("STATUS", Align::Left),
        ("PATH", Align::Left),
    ])
    .indent("  ")
    .header_style(Style::Dim);
    for entry in entries {
        table.push_row([
            Cell::plain(&entry.runtime_version),
            Cell::new(&entry.backend, Style::Bold),
            Cell::plain(&entry.profile),
            Cell::plain(&entry.pack_version),
            Cell::plain(&entry.execution_mode),
            Cell::plain(format_file_size(entry.installed_bytes)),
            if entry.valid {
                Cell::new("✓ valid", Style::Green)
            } else {
                Cell::new("✗ invalid", Style::Red)
            },
            Cell::new(entry.path.display().to_string(), Style::Dim),
        ]);
    }
    text.push_str(&table.render(a));

    let total: u64 = entries.iter().map(|entry| entry.installed_bytes).sum();
    let invalid = entries.iter().filter(|entry| !entry.valid).count();
    let mut summary = format!(
        "{} · {} on disk",
        count(entries.len(), "pack", "packs"),
        format_file_size(total)
    );
    if invalid > 0 {
        summary.push_str(&format!(" · {invalid} invalid"));
    }
    text.push_str(&format!("\n  {}\n", a.dim(&summary)));
    if invalid > 0 {
        text.push_str(&format!(
            "  {}\n",
            a.dim("`kapsl backend ensure <model>` reinstalls an invalid pack")
        ));
    }
    text.push('\n');
    text
}

fn render_pruned(summary: PruneSummary, output: &Output) -> String {
    if !output.decorated {
        return format!(
            "Pruned {} backend cache item(s), reclaiming {} bytes.\n",
            summary.entries, summary.bytes
        );
    }
    if summary.entries == 0 {
        return done_line(output, "Nothing to prune", "");
    }
    done_line(
        output,
        &format!(
            "Pruned {}",
            count(summary.entries, "backend cache item", "backend cache items")
        ),
        &format!("{} reclaimed", format_file_size(summary.bytes)),
    )
}

/// What a provider pack makes available, printed after the install.
fn provider_advice(provider: ProviderPackage) -> &'static [&'static str] {
    match provider {
        ProviderPackage::Cuda12 => {
            &["CUDA 12 is now available to Kapsl's automatic provider selection."]
        }
        ProviderPackage::TensorRt10 => &[
            "TensorRT 10 is now available to packages that declare `preferred_provider: tensorrt`.",
            "Set KAPSL_PROVIDER_POLICY=manifest to require the package-declared provider.",
        ],
    }
}

/// The line for one step of a provider install, printed as it happens.
fn render_provider_event(event: &ProviderInstallEvent, output: &Output) -> String {
    let a = &output.ansi;
    match (event, output.decorated) {
        (ProviderInstallEvent::AlreadyInstalled { pack }, false) => {
            format!("{pack} provider pack is already installed.\n")
        }
        (ProviderInstallEvent::Downloading { pack, version }, false) => {
            format!("Downloading {pack} provider pack for Kapsl {version}...\n")
        }
        (ProviderInstallEvent::Installed { pack, install_dir }, false) => {
            format!("Installed {pack} into {}.\n", install_dir.display())
        }
        (ProviderInstallEvent::AlreadyInstalled { pack }, true) => {
            done_line(output, &a.bold(pack), "already installed")
        }
        (ProviderInstallEvent::Downloading { pack, version }, true) => format!(
            "  {}  {}  {}\n",
            a.teal("↓"),
            a.bold(pack),
            a.dim(&format!("downloading the pack for Kapsl {version}…"))
        ),
        (ProviderInstallEvent::Installed { pack, install_dir }, true) => {
            let mut text = done_line(output, &a.bold(pack), "installed");
            text.push_str(&format!(
                "     {}\n",
                a.teal(&install_dir.display().to_string())
            ));
            text
        }
    }
}

/// What the installed packs make available, printed once all are in place.
fn render_provider_done(provider: ProviderPackage, output: &Output) -> String {
    let advice = provider_advice(provider);
    if !output.decorated {
        let mut text = String::from("\nProvider installation complete.\n");
        for line in advice {
            text.push_str(line);
            text.push('\n');
        }
        return text;
    }
    let mut text = String::from("\n");
    for line in advice {
        text.push_str(&format!("  {}\n", output.ansi.dim(line)));
    }
    text
}

fn render_bundle(summary: &BundleSummary, output: &Output) -> String {
    let a = &output.ansi;
    if !output.decorated {
        return format!(
            "Created {} for {} model(s) with {} deduplicated backend pack(s) targeting {}.\n",
            summary.output.display(),
            summary.models,
            summary.backend_packs,
            summary.target
        );
    }
    let name = summary
        .output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| summary.output.display().to_string());
    let size = std::fs::metadata(&summary.output)
        .map(|metadata| format!("{} · ", format_file_size(metadata.len())))
        .unwrap_or_default();
    let mut text = done_line(
        output,
        &a.bold(&name),
        &format!(
            "{size}{} · {} · {}",
            count(summary.models, "model", "models"),
            count(summary.backend_packs, "backend pack", "backend packs"),
            summary.target
        ),
    );
    text.push_str(&format!(
        "     {}\n",
        a.teal(&summary.output.display().to_string())
    ));
    text
}

/// `1 pack`, `3 packs`.
fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

#[cfg(test)]
mod tests {
    use super::{
        constraints_text, render_backend_list, render_bundle, render_ensured, render_provider_done,
        render_provider_event, render_pruned,
    };
    use crate::app::cli::commands::test_support::strip_ansi;
    use kapsl_backend_host::{
        BackendCacheEntry, BundleSummary, EnsuredBackend, PackConstraints, ProviderInstallEvent,
        ProviderPackage, PruneSummary,
    };
    use kapsl_terminal::Output;
    use std::path::PathBuf;

    fn entry(
        backend: &str,
        profile: &str,
        version: &str,
        bytes: u64,
        valid: bool,
    ) -> BackendCacheEntry {
        BackendCacheEntry {
            runtime_version: "0.3.1".to_string(),
            backend: backend.to_string(),
            profile: profile.to_string(),
            pack_version: version.to_string(),
            execution_mode: "native".to_string(),
            installed_bytes: bytes,
            path: PathBuf::from(format!("/cache/0.3.1/{backend}/{profile}")),
            valid,
        }
    }

    fn two_packs() -> Vec<BackendCacheEntry> {
        vec![
            entry("llama-cpp", "cpu", "b4000-kapsl.3", 12_582_912, true),
            entry("onnxruntime", "cuda12", "1.23.2", 1_288_490_189, false),
        ]
    }

    fn outcomes() -> Vec<EnsuredBackend> {
        vec![
            EnsuredBackend::Pack {
                backend: "vllm".to_string(),
                profile: "cuda12".to_string(),
                path: PathBuf::from("/cache/vllm"),
                selection_reason: None,
                constraints: None,
            },
            EnsuredBackend::Pack {
                backend: "onnxruntime".to_string(),
                profile: "cuda12".to_string(),
                path: PathBuf::from("/cache/ort"),
                selection_reason: Some("best match for CUDA 12.6".to_string()),
                constraints: Some(PackConstraints {
                    accelerator: "cuda".to_string(),
                    minimum_cuda: Some("12.0".to_string()),
                    minimum_driver: Some("525.60".to_string()),
                }),
            },
            EnsuredBackend::EmbeddedOnnx {
                model: "vision".to_string(),
                reason: "KAPSL_GENERIC_NATIVE_PACKS=0".to_string(),
            },
            EnsuredBackend::InProcess {
                model: "chat".to_string(),
                backend: "llama".to_string(),
            },
        ]
    }

    /// What `kapsl backend ensure` prints for `outcomes()`, model by model.
    fn ensure_output(output: &Output) -> String {
        outcomes()
            .iter()
            .map(|outcome| render_ensured(outcome, output))
            .collect()
    }

    #[test]
    fn piped_ensure_prints_the_lines_it_always_printed() {
        assert_eq!(
            ensure_output(&Output::plain()),
            "Ensured backend vllm/cuda12 at /cache/vllm\n\
             Ensured backend onnxruntime/cuda12 at /cache/ort (best match for CUDA 12.6)\n\
             \x20 constraints: accelerator=cuda minimum_cuda=12.0 minimum_driver=525.60\n\
             vision uses the embedded ORT rollback (KAPSL_GENERIC_NATIVE_PACKS=0)\n\
             chat uses the in-process llama backend; no lazy pack is required by this runtime build\n"
        );
    }

    #[test]
    fn ensure_on_a_terminal_marks_each_backend() {
        assert_eq!(
            ensure_output(&Output::decorated(false)),
            "  ✓  vllm/cuda12  /cache/vllm\n\
             \x20 ✓  onnxruntime/cuda12  /cache/ort  (best match for CUDA 12.6)\n\
             \x20    constraints: accelerator=cuda minimum_cuda=12.0 minimum_driver=525.60\n\
             \x20 ✓  vision  uses the embedded ORT rollback  (KAPSL_GENERIC_NATIVE_PACKS=0)\n\
             \x20 ✓  chat  uses the in-process llama backend  (no pack needed)\n"
        );
    }

    #[test]
    fn describes_declared_pack_constraints() {
        let mut constraints = PackConstraints {
            accelerator: "cuda".to_string(),
            minimum_cuda: Some("12.0".to_string()),
            minimum_driver: Some("525.60".to_string()),
        };
        assert_eq!(
            constraints_text(&constraints),
            "accelerator=cuda minimum_cuda=12.0 minimum_driver=525.60"
        );
        constraints.accelerator = "cpu".to_string();
        constraints.minimum_cuda = None;
        constraints.minimum_driver = None;
        assert_eq!(
            constraints_text(&constraints),
            "accelerator=cpu minimum_cuda=none minimum_driver=none"
        );
    }

    #[test]
    fn piped_backend_list_stays_tab_separated_with_raw_bytes() {
        assert_eq!(
            render_backend_list(&two_packs(), &Output::plain()),
            "RUNTIME\tBACKEND\tPROFILE\tVERSION\tMODE\tSIZE\tSTATUS\tPATH\n\
             0.3.1\tllama-cpp\tcpu\tb4000-kapsl.3\tnative\t12582912\tvalid\t/cache/0.3.1/llama-cpp/cpu\n\
             0.3.1\tonnxruntime\tcuda12\t1.23.2\tnative\t1288490189\tinvalid\t/cache/0.3.1/onnxruntime/cuda12\n"
        );
        assert_eq!(
            render_backend_list(&[], &Output::plain()),
            "No backend packs are installed.\n"
        );
    }

    #[test]
    fn backend_list_on_a_terminal_is_a_table_with_sizes_and_a_summary() {
        assert_eq!(
            render_backend_list(&two_packs(), &Output::decorated(false)),
            "\n  ▌ Backend packs\n\
             \n\
             \x20 RUNTIME  BACKEND      PROFILE  VERSION        MODE     SIZE  STATUS     PATH\n\
             \x20 0.3.1    llama-cpp    cpu      b4000-kapsl.3  native   12MB  ✓ valid    /cache/0.3.1/llama-cpp/cpu\n\
             \x20 0.3.1    onnxruntime  cuda12   1.23.2         native  1.2GB  ✗ invalid  /cache/0.3.1/onnxruntime/cuda12\n\
             \n\
             \x20 2 packs · 1.2GB on disk · 1 invalid\n\
             \x20 `kapsl backend ensure <model>` reinstalls an invalid pack\n\
             \n"
        );
        assert_eq!(
            render_backend_list(&[], &Output::decorated(false)),
            "\n  ▌ Backend packs\n\n  No backend packs are installed.\n\n"
        );
    }

    #[test]
    fn colour_keeps_the_backend_columns_where_they_were() {
        let coloured = render_backend_list(&two_packs(), &Output::decorated(true));
        assert!(coloured.contains("\x1b[31m✗ invalid\x1b[0m"));
        assert_eq!(
            strip_ansi(&coloured),
            render_backend_list(&two_packs(), &Output::decorated(false))
        );
    }

    #[test]
    fn prune_reports_items_and_reclaimed_size() {
        let pruned = PruneSummary {
            entries: 3,
            bytes: 1_048_576,
        };
        assert_eq!(
            render_pruned(pruned, &Output::plain()),
            "Pruned 3 backend cache item(s), reclaiming 1048576 bytes.\n"
        );
        assert_eq!(
            render_pruned(pruned, &Output::decorated(false)),
            "  ✓  Pruned 3 backend cache items  1MB reclaimed\n"
        );
        assert_eq!(
            render_pruned(
                PruneSummary {
                    entries: 0,
                    bytes: 0
                },
                &Output::decorated(false)
            ),
            "  ✓  Nothing to prune\n"
        );
    }

    /// A TensorRT install where CUDA 12 was already there.
    fn tensorrt_events() -> Vec<ProviderInstallEvent> {
        vec![
            ProviderInstallEvent::AlreadyInstalled { pack: "CUDA 12" },
            ProviderInstallEvent::Downloading {
                pack: "TensorRT 10",
                version: "0.3.1".to_string(),
            },
            ProviderInstallEvent::Installed {
                pack: "TensorRT 10",
                install_dir: PathBuf::from("C:/Kapsl"),
            },
        ]
    }

    /// What `kapsl provider install tensorrt10` prints for `tensorrt_events()`.
    fn provider_output(output: &Output) -> String {
        let mut text: String = tensorrt_events()
            .iter()
            .map(|event| render_provider_event(event, output))
            .collect();
        text.push_str(&render_provider_done(ProviderPackage::TensorRt10, output));
        text
    }

    #[test]
    fn piped_provider_install_keeps_its_wording() {
        assert_eq!(
            provider_output(&Output::plain()),
            "CUDA 12 provider pack is already installed.\n\
             Downloading TensorRT 10 provider pack for Kapsl 0.3.1...\n\
             Installed TensorRT 10 into C:/Kapsl.\n\
             \n\
             Provider installation complete.\n\
             TensorRT 10 is now available to packages that declare `preferred_provider: tensorrt`.\n\
             Set KAPSL_PROVIDER_POLICY=manifest to require the package-declared provider.\n"
        );
    }

    #[test]
    fn provider_install_on_a_terminal_marks_each_pack() {
        assert_eq!(
            provider_output(&Output::decorated(false)),
            "  ✓  CUDA 12  already installed\n\
             \x20 ↓  TensorRT 10  downloading the pack for Kapsl 0.3.1…\n\
             \x20 ✓  TensorRT 10  installed\n\
             \x20    C:/Kapsl\n\
             \n\
             \x20 TensorRT 10 is now available to packages that declare `preferred_provider: tensorrt`.\n\
             \x20 Set KAPSL_PROVIDER_POLICY=manifest to require the package-declared provider.\n"
        );
    }

    #[test]
    fn bundle_names_the_file_and_what_it_holds() {
        let summary = BundleSummary {
            output: PathBuf::from("out/models.kapsl-bundle"),
            models: 2,
            backend_packs: 1,
            target: "linux-x86_64-cuda".to_string(),
        };
        assert_eq!(
            render_bundle(&summary, &Output::plain()),
            "Created out/models.kapsl-bundle for 2 model(s) with 1 deduplicated backend pack(s) targeting linux-x86_64-cuda.\n"
        );
        assert_eq!(
            render_bundle(&summary, &Output::decorated(false)),
            "  ✓  models.kapsl-bundle  2 models · 1 backend pack · linux-x86_64-cuda\n\
             \x20    out/models.kapsl-bundle\n"
        );
    }
}
