//! The backends a model can be packaged or run with, as the guided
//! `kapsl build` and `kapsl run` offer them: each backend of the signed index
//! with a pack that serves the model's format, model type and task, and the
//! placements its packs run in. A build offers what runs on some host, since
//! the package may go to another one; a run offers what runs on this host.

use crate::manager::{host_install_target, BackendManager, SignedPackCatalog};
use kapsl_core::ModelContract;
use kapsl_engine_core::runtime::model::{
    current_platform, AcceleratorPreference, BackendAccelerator, BackendRequest, BackendSelector,
    BackendSource, BackendTarget, PackCatalog,
};
use kapsl_engine_core::runtime::resources::{pack_placements, Placement};
use kapsl_engine_core::DynError;
use kapsl_hal::device::DeviceInfo;
use kapsl_pack_manifest::PackManifest;

/// A backend that serves a model, and where its packs can run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendOffer {
    /// The backend id.
    pub backend: String,
    /// The other ids its packs declare, sorted.
    pub aliases: Vec<String>,
    /// Where a load on one of its packs can run, in the order of
    /// [`Placement::ALL`].
    pub placements: Vec<Placement>,
}

impl BackendOffer {
    /// Whether `name` is the id or an alias of this backend.
    pub fn is_named(&self, name: &str) -> bool {
        self.backend == name || self.aliases.iter().any(|alias| alias == name)
    }
}

/// The backends of this release's signed index with a pack that serves
/// `contract` on some host, sorted by id. The index is read as
/// `kapsl backend-plan` reads it: fetched when there is no fresh copy, and
/// only the cached copy when Kapsl is offline (`KAPSL_OFFLINE`).
pub fn backends_serving(contract: &ModelContract) -> Result<Vec<BackendOffer>, DynError> {
    let manager = BackendManager::from_env(false)?;
    let packs = SignedPackCatalog::new(manager.clone()).candidates()?;
    // Only what a pack serves is compared, so any host will do.
    let any_host = BackendTarget {
        platform: current_platform(),
        architecture: std::env::consts::ARCH.to_string(),
        accelerator: BackendAccelerator::Cpu,
        cuda_version: None,
        driver_version: None,
    };
    let selector = BackendSelector::new(any_host, manager.runtime_version())?;
    Ok(offers(packs.iter().filter(|pack| {
        selector.any_pack_serves([*pack], contract)
    })))
}

/// The backends that serve `contract` on this host, whose devices are
/// `device_info`, for a package that asks for the accelerator builds of
/// `accelerators`: those a load would get a pack of, each with the
/// placements it could ask for. No container is offered when Docker does not
/// answer. The index is read as the load reads it; `offline` is
/// `kapsl run --offline`.
pub fn backends_running(
    contract: &ModelContract,
    accelerators: &AcceleratorPreference,
    device_info: &DeviceInfo,
    offline: bool,
) -> Result<Vec<BackendOffer>, DynError> {
    let manager = BackendManager::from_env(crate::installed_packs_only(offline))?;
    let packs = SignedPackCatalog::new(manager.clone()).candidates()?;
    let (host, _) = host_install_target(device_info);
    let selector =
        BackendSelector::new(host, manager.runtime_version())?.preferring(accelerators.clone());
    let mut offers = offers_here(&selector, &packs, contract);
    let in_container = |offer: &BackendOffer| offer.placements.contains(&Placement::Container);
    if offers.iter().any(in_container) && !manager.docker_answers() {
        keep_placements(&mut offers, |_, placement| {
            placement != Placement::Container
        });
    }
    Ok(offers)
}

/// The offers of the `packs` that serve `contract`, kept to the placements
/// in which `selector` finds the backend a pack, as it does for a load that
/// names both.
fn offers_here(
    selector: &BackendSelector,
    packs: &[PackManifest],
    contract: &ModelContract,
) -> Vec<BackendOffer> {
    let mut offers = offers(
        packs
            .iter()
            .filter(|pack| selector.any_pack_serves([*pack], contract)),
    );
    keep_placements(&mut offers, |backend, placement| {
        let request = BackendRequest::Pack(backend.to_string());
        selector
            .placing(Some(placement))
            .select(packs, contract, &request, BackendSource::LoadRequest)
            .is_ok()
    });
    offers
}

/// Keep the placements of each offer that `keep` accepts for its backend,
/// and the offers that have one left.
fn keep_placements(offers: &mut Vec<BackendOffer>, keep: impl Fn(&str, Placement) -> bool) {
    offers.retain_mut(|offer| {
        let backend = &offer.backend;
        offer
            .placements
            .retain(|placement| keep(backend, *placement));
        !offer.placements.is_empty()
    });
}

/// One offer for each backend of `packs`, sorted by backend id.
fn offers<'a>(packs: impl IntoIterator<Item = &'a PackManifest>) -> Vec<BackendOffer> {
    let mut offers: Vec<BackendOffer> = Vec::new();
    for pack in packs {
        let index = match offers
            .iter()
            .position(|offer| offer.backend == pack.backend)
        {
            Some(index) => index,
            None => {
                offers.push(BackendOffer {
                    backend: pack.backend.clone(),
                    aliases: Vec::new(),
                    placements: Vec::new(),
                });
                offers.len() - 1
            }
        };
        let offer = &mut offers[index];
        for alias in &pack.aliases {
            if !offer.aliases.contains(alias) {
                offer.aliases.push(alias.clone());
            }
        }
        for placement in pack_placements(pack) {
            if !offer.placements.contains(&placement) {
                offer.placements.push(placement);
            }
        }
    }
    for offer in &mut offers {
        offer.aliases.sort();
        offer
            .placements
            .sort_by_key(|placement| Placement::ALL.iter().position(|known| known == placement));
    }
    offers.sort_by(|left, right| left.backend.cmp(&right.backend));
    offers
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// A pack of `backend` that serves GGUF generation.
    fn pack(backend: &str, mode: &str, edit: impl FnOnce(&mut Value)) -> PackManifest {
        let native = mode == "native";
        let mut manifest = json!({
            "schema_version": 1,
            "backend": backend,
            "profile": "cpu",
            "pack_version": "1.0.0",
            "runtime_abi": 1,
            "adapter_abi": if native { "kapsl-backend-v1" } else { "kapsl-managed-v1" },
            "compatible_kapsl": "*",
            "platform": "linux-x86_64",
            "architecture": "x86_64",
            "accelerator_profile": "cpu",
            "accelerator_requirements": { "kind": "cpu" },
            "execution_mode": mode,
            "formats": ["gguf"],
            "model_types": ["causal-lm"],
            "tasks": ["generate"],
            "capabilities": {
                "batching": true,
                "streaming": true,
                "cancellation": true,
                "memory_reporting": true,
                "governed_device_allocator": false,
                "scoped_device_allocator": false,
                "kv_participation": false,
                "concurrent_inference": true
            },
            "memory_behavior": {
                "planned_reporting": true,
                "live_reporting": true,
                "request_reporting": true,
                "synchronize_before_free": false
            },
            "priority": 0,
            "entrypoint": if native { "lib/libfake.so" } else { "bin/fake" },
            "installed_bytes": 1024,
            "files": {
                (if native { "lib/libfake.so" } else { "bin/fake" }): "1".repeat(64),
                "LICENSE": "2".repeat(64)
            },
            "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
        });
        if native {
            manifest["kv_mode"] = json!("native");
            manifest["memory_behavior"]["device_allocation"] = json!("none");
            manifest["accelerator_requirements"] = json!({
                "kind": "cpu",
                "execution_providers": ["cpu"],
                "implicit_cpu_fallback": false
            });
        }
        edit(&mut manifest);
        PackManifest::from_value(manifest).expect("a valid pack manifest")
    }

    #[test]
    fn a_backend_offers_every_placement_of_its_packs() {
        let library = pack("fake-native", "native", |manifest| {
            manifest["aliases"] = json!(["fake_native"]);
        });
        let program = pack("fake-managed", "managed", |_| {});
        let in_image = pack("fake-managed", "managed", |manifest| {
            manifest["profile"] = json!("image");
            manifest["container"] = json!({
                "image": format!("registry.example.com/fake@sha256:{}", "4".repeat(64)),
                "image_bytes": 1
            });
        });

        let offered = offers([&in_image, &library, &program]);
        assert_eq!(
            offered,
            [
                BackendOffer {
                    backend: "fake-managed".to_string(),
                    aliases: Vec::new(),
                    placements: vec![Placement::Process, Placement::Container],
                },
                BackendOffer {
                    backend: "fake-native".to_string(),
                    aliases: vec!["fake_native".to_string()],
                    placements: vec![Placement::Native, Placement::Process],
                },
            ]
        );
        assert!(offered[1].is_named("fake_native"));
        assert!(offered[1].is_named("fake-native"));
        assert!(!offered[1].is_named("fake-managed"));
    }

    #[test]
    fn a_run_is_offered_only_what_a_load_on_this_host_gets() {
        let windows = |manifest: &mut Value| manifest["platform"] = json!("windows-x86_64");
        let cuda = |manifest: &mut Value| {
            manifest["profile"] = json!("cuda");
            manifest["accelerator_profile"] = json!("cuda");
            manifest["accelerator_requirements"] = json!({ "kind": "cuda" });
        };
        let in_image = |manifest: &mut Value| {
            manifest["profile"] = json!("image");
            manifest["container"] = json!({
                "image": format!("registry.example.com/fake@sha256:{}", "4".repeat(64)),
                "image_bytes": 1
            });
        };
        let packs = [
            pack("library", "native", |_| {}),
            pack("library", "native", windows),
            pack("program", "managed", |_| {}),
            pack("program", "managed", in_image),
            pack("server", "managed", cuda),
        ];
        let generation = ModelContract {
            format: "gguf".to_string(),
            model_type: "causal-lm".to_string(),
            task: "generate".to_string(),
        };
        let on = |host: &str, accelerators: AcceleratorPreference| {
            let host = BackendTarget::from_triple(host).unwrap();
            let selector = BackendSelector::new(host, "0.3.4")
                .unwrap()
                .preferring(accelerators);
            offers_here(&selector, &packs, &generation)
                .into_iter()
                .map(|offer| (offer.backend, offer.placements))
                .collect::<Vec<_>>()
        };
        let any = AcceleratorPreference::default;
        let library = (
            "library".to_string(),
            vec![Placement::Native, Placement::Process],
        );
        let program = (
            "program".to_string(),
            vec![Placement::Process, Placement::Container],
        );
        let server = ("server".to_string(), vec![Placement::Process]);

        // Windows has a pack of the library only.
        assert_eq!(on("windows-x86_64-cpu", any()), [library.clone()]);
        // The server needs a CUDA device.
        assert_eq!(
            on("linux-x86_64-cpu", any()),
            [library.clone(), program.clone()]
        );
        assert_eq!(
            on("linux-x86_64-cuda", any()),
            [library.clone(), program.clone(), server]
        );
        // A package that asks for the CPU gets no CUDA pack.
        let cpu = AcceleratorPreference::new([kapsl_pack_manifest::AcceleratorProfile::Cpu]);
        assert_eq!(on("linux-x86_64-cuda", cpu), [library, program]);
        // Nothing runs where no pack is made for.
        assert!(on("linux-aarch64-cpu", any()).is_empty());
    }

    #[test]
    fn an_offer_goes_with_its_last_placement() {
        let offer = |backend: &str, placements: &[Placement]| BackendOffer {
            backend: backend.to_string(),
            aliases: Vec::new(),
            placements: placements.to_vec(),
        };
        let mut offers = vec![
            offer("both", &[Placement::Process, Placement::Container]),
            offer("image-only", &[Placement::Container]),
        ];
        keep_placements(&mut offers, |_, placement| {
            placement != Placement::Container
        });
        assert_eq!(offers, [offer("both", &[Placement::Process])]);
    }
}
