//! Choosing the backend pack of one load from the pack manifests alone.

use super::{
    compare_pack_versions, AcceleratorPreference, BackendAccelerator, BackendRequest,
    BackendSource, BackendTarget, PackHostNeeds,
};
use crate::runtime::resources::{pack_placements, Placement};
use kapsl_core::ModelContract;
use kapsl_pack_manifest::{AcceleratorProfile, ExecutionMode, PackManifest};
use semver::{Version, VersionReq};
use std::cmp::Ordering;
use std::collections::HashSet;

/// The pack chosen for one load.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackSelection {
    pub manifest: PackManifest,
}

impl PackSelection {
    /// The backend id of the pack.
    pub fn pack_id(&self) -> &str {
        &self.manifest.backend
    }

    /// Which build of the backend the pack is, for example `cpu` or `cuda12`.
    pub fn profile(&self) -> &str {
        &self.manifest.profile
    }

    pub fn execution_mode(&self) -> ExecutionMode {
        self.manifest.execution_mode
    }
}

/// Which backend pack serves one load, and why.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendDecision {
    pub requested: BackendRequest,
    pub source: BackendSource,
    pub selected: PackSelection,
    pub reason: String,
}

/// Why a pack cannot serve one load.
enum Rejection {
    /// The pack does not serve the model, on any host.
    Model(String),
    /// The pack serves the model, but not on this host or engine version.
    Host(String),
    /// The pack serves the model here in these placements, and the load asks
    /// for another.
    Placement(Vec<Placement>),
}

/// Chooses the backend pack of a load for one host and one engine version.
///
/// It reads only what pack manifests declare: the ids, what the pack serves,
/// where it runs and its priority, and the accelerator builds and the
/// placement the load asks for.
#[derive(Clone, Debug)]
pub struct BackendSelector {
    target: BackendTarget,
    runtime_version: Version,
    accelerators: AcceleratorPreference,
    placement: Option<Placement>,
}

impl BackendSelector {
    pub fn new(target: BackendTarget, runtime_version: &str) -> Result<Self, String> {
        let runtime_version = Version::parse(runtime_version).map_err(|error| {
            format!("runtime version `{runtime_version}` is not valid semver: {error}")
        })?;
        Ok(Self {
            target,
            runtime_version,
            accelerators: AcceleratorPreference::default(),
            placement: None,
        })
    }

    pub fn target(&self) -> &BackendTarget {
        &self.target
    }

    /// This selector for a package that asks for the accelerator builds of
    /// `accelerators`, best first.
    pub fn preferring(&self, accelerators: AcceleratorPreference) -> Self {
        Self {
            accelerators,
            ..self.clone()
        }
    }

    /// This selector for a load that asks to run in `placement`: it takes
    /// only packs that run there ([`pack_placements`]). A pack whose manifest
    /// names a container image runs only in it, and a pack that names none
    /// never runs in a container. `None` asks for nothing.
    pub fn placing(&self, placement: Option<Placement>) -> Self {
        Self {
            placement,
            ..self.clone()
        }
    }

    /// Choose among `packs` the one that serves `contract` for `request`.
    ///
    /// A request that names a backend considers only the packs with that id
    /// or alias. A package that asks for accelerator builds gets only packs
    /// of those builds, and the build it names first wins. Among the rest
    /// the highest `priority` wins, and two packs of one backend with the
    /// same priority are ordered by pack version. Packs that stay level, and
    /// equally ranked packs of different backends, are refused as
    /// ambiguous: the engine does not guess.
    ///
    /// A load that asks for a placement gets only the packs that run there
    /// (see [`Self::placing`]). One that asks for none gets a pack that runs
    /// outside a container before one that runs in a container image, so a
    /// container pack serves it only when its backend has nothing else.
    ///
    /// A pack built for the CPU needs no accelerator, so it also runs on a
    /// host that has one. There it serves a package that asks for the CPU,
    /// and otherwise only a backend that has no pack for an accelerator for
    /// this model: where a backend has one, a load must not land on the CPU
    /// because that pack does not fit the host.
    ///
    /// A TensorRT pack serves only a package that names `tensorrt`. It then
    /// runs on a CUDA host too: the pack brings its own TensorRT runtime.
    pub fn select<'a>(
        &self,
        packs: impl IntoIterator<Item = &'a PackManifest>,
        contract: &ModelContract,
        request: &BackendRequest,
        source: BackendSource,
    ) -> Result<BackendDecision, String> {
        let packs: Vec<&PackManifest> = packs.into_iter().collect();
        let asked = asked(request, source);
        let named: Vec<&PackManifest> = match request.pack_id() {
            Some(id) => {
                let named: Vec<_> = packs
                    .iter()
                    .copied()
                    .filter(|pack| pack.names().any(|name| name == id))
                    .collect();
                if named.is_empty() {
                    return Err(format!(
                        "{asked}, but no backend pack has that id or alias; {}",
                        known_backends(&packs)
                    ));
                }
                named
            }
            None => packs,
        };

        let checked: Vec<(&PackManifest, Option<Rejection>)> = named
            .into_iter()
            .map(|pack| (pack, self.rejection(pack, contract)))
            .collect();
        // The backends that have a pack for an accelerator for this model,
        // whether or not that pack runs here.
        let accelerated: HashSet<&str> = checked
            .iter()
            .filter(|(pack, rejection)| {
                !built_for_cpu(pack) && !matches!(rejection, Some(Rejection::Model(_)))
            })
            .map(|(pack, _)| pack.backend.as_str())
            .collect();
        let mut compatible = Vec::new();
        let mut rejected = Vec::new();
        for (pack, rejection) in checked {
            let left_to_accelerator = self.on_accelerator()
                && built_for_cpu(pack)
                && !self.accelerators.names(AcceleratorProfile::Cpu)
                && accelerated.contains(pack.backend.as_str());
            match rejection {
                None | Some(Rejection::Placement(_)) if left_to_accelerator => {
                    rejected.push((
                        pack,
                        Rejection::Host(format!(
                            "is built for the CPU, and a load on a {} host does not fall back \
                             to the CPU of a backend that has packs for an accelerator",
                            self.target.accelerator.as_str()
                        )),
                    ));
                }
                Some(rejection) => rejected.push((pack, rejection)),
                None => compatible.push(pack),
            }
        }
        compatible.sort_by(|left, right| self.rank(left, right));

        let Some(&selected) = compatible.first() else {
            return Err(self.refusal(&rejected, contract, request, &asked));
        };
        let on = format!("{contract} on {}", self.host());

        let level: Vec<String> = compatible
            .iter()
            .copied()
            .filter(|pack| self.level(pack, selected))
            .map(identity)
            .collect();
        if level.len() > 1 {
            return Err(format!(
                "backend selection is ambiguous between equally ranked packs for {on}: {}; name \
                 one backend, or give the packs distinct priorities",
                level.join(", ")
            ));
        }

        Ok(BackendDecision {
            requested: request.clone(),
            source,
            reason: format!(
                "{asked}: {} version {} serves {on}",
                identity(selected),
                selected.pack_version
            ),
            selected: PackSelection {
                manifest: selected.clone(),
            },
        })
    }

    /// Choose the pack of the backend with id or alias `id` that runs here
    /// when no model is named: the pack `kapsl backend install` fetches
    /// before a model needs it.
    ///
    /// The host rules of [`Self::select`] apply, and the builds are taken in
    /// the target's order: on a TensorRT target the TensorRT build, then the
    /// CUDA build, then the CPU build; on a CUDA target the CUDA build, then
    /// the CPU build; on a CPU target the CPU build. Among the packs of one
    /// build the highest `priority` wins, then the newest version.
    pub fn select_backend<'a>(
        &self,
        packs: impl IntoIterator<Item = &'a PackManifest>,
        id: &str,
    ) -> Result<PackSelection, String> {
        let packs: Vec<&PackManifest> = packs.into_iter().collect();
        let named: Vec<&PackManifest> = packs
            .iter()
            .copied()
            .filter(|pack| pack.names().any(|name| name == id))
            .collect();
        if named.is_empty() {
            return Err(format!(
                "no backend pack has the id or alias `{id}`; {}",
                known_backends(&packs)
            ));
        }
        let builds = match self.target.accelerator {
            BackendAccelerator::Cpu => vec![AcceleratorProfile::Cpu],
            BackendAccelerator::Cuda => vec![AcceleratorProfile::Cuda, AcceleratorProfile::Cpu],
            BackendAccelerator::TensorRt => vec![
                AcceleratorProfile::Tensorrt,
                AcceleratorProfile::Cuda,
                AcceleratorProfile::Cpu,
            ],
        };
        // A TensorRT build runs only for a target that names TensorRT.
        let selector = if self.target.accelerator == BackendAccelerator::TensorRt {
            self.preferring(AcceleratorPreference::new(builds.clone()))
        } else {
            self.preferring(AcceleratorPreference::default())
        };
        let build = |pack: &PackManifest| {
            builds
                .iter()
                .position(|profile| *profile == pack.accelerator_profile)
                .unwrap_or(usize::MAX)
        };
        let mut compatible = Vec::new();
        let mut rejected = Vec::new();
        for pack in named {
            match selector.host_rejection(pack) {
                None => compatible.push(pack),
                Some(rejection) => rejected.push((pack, rejection)),
            }
        }
        compatible.sort_by(|left, right| {
            build(left)
                .cmp(&build(right))
                .then_with(|| selector.rank(left, right))
        });
        match compatible.first() {
            Some(&selected) => Ok(PackSelection {
                manifest: selected.clone(),
            }),
            None => Err(format!(
                "backend `{id}` has no pack for {}{}",
                self.host(),
                rejected_note(&self.reasons(&rejected, true))
            )),
        }
    }

    /// The host, as a message names it.
    fn host(&self) -> String {
        format!(
            "{} ({})",
            self.target.platform,
            self.target.accelerator.as_str()
        )
    }

    /// Why none of the packs in `rejected` serves `contract`. When only the
    /// placement the load asks for keeps a pack from it, this says which
    /// placements to ask for instead.
    fn refusal(
        &self,
        rejected: &[(&PackManifest, Rejection)],
        contract: &ModelContract,
        request: &BackendRequest,
        asked: &str,
    ) -> String {
        let named = request.pack_id().is_some();
        let host = self.host();
        let runs_in: Vec<Placement> = Placement::ALL
            .into_iter()
            .filter(|placement| {
                rejected.iter().any(|(_, rejection)| {
                    matches!(rejection, Rejection::Placement(placements)
                        if placements.contains(placement))
                })
            })
            .collect();
        if let Some(placement) = self.placement.filter(|_| !runs_in.is_empty()) {
            let place = placement.described();
            let refused = if named {
                format!(", which cannot run {place} on {host}")
            } else {
                format!(" found no backend pack that can serve {contract} {place} on {host}")
            };
            // A pack that does run in that placement has another reason.
            let others = rejected
                .iter()
                .filter(|(pack, _)| pack_placements(pack).contains(&placement));
            return format!(
                "{asked}{refused}; set the placement to {}{}",
                listed(&runs_in),
                rejected_note(&self.reasons(others, named))
            );
        }
        let reasons = self.reasons(rejected, named);
        if named {
            format!(
                "{asked}, but none of its packs can serve {contract} on {host}{}",
                rejected_note(&reasons)
            )
        } else {
            let note = if reasons.is_empty() {
                "; no backend pack serves this model".to_string()
            } else {
                rejected_note(&reasons)
            };
            format!("{asked} found no backend pack that can serve {contract} on {host}{note}")
        }
    }

    /// The reasons of the rejected packs worth naming. A load that names no
    /// backend (`named`) hears only of the packs that serve the model but not
    /// here: the rest never were candidates. A release has a build of most
    /// packs for each platform under the same name, so the packs of other
    /// platforms are left out when one for this platform is named.
    fn reasons<'a>(
        &self,
        rejected: impl IntoIterator<Item = &'a (&'a PackManifest, Rejection)>,
        named: bool,
    ) -> Vec<String> {
        let reasons: Vec<(&PackManifest, &String)> = rejected
            .into_iter()
            .filter_map(|(pack, rejection)| match rejection {
                Rejection::Host(reason) => Some((*pack, reason)),
                Rejection::Model(reason) if named => Some((*pack, reason)),
                Rejection::Model(_) | Rejection::Placement(_) => None,
            })
            .collect();
        let for_this_platform = |pack: &PackManifest| pack.platform == self.target.platform;
        let any_here = reasons.iter().any(|(pack, _)| for_this_platform(pack));
        reasons
            .into_iter()
            .filter(|(pack, _)| !any_here || for_this_platform(pack))
            .map(|(pack, reason)| format!("{}: {reason}", identity(pack)))
            .collect()
    }

    /// Whether one of `packs` serves `contract` on some host and engine
    /// version: the model is one a backend pack is made for, whether or not
    /// that pack can be chosen here.
    pub fn any_pack_serves<'a>(
        &self,
        packs: impl IntoIterator<Item = &'a PackManifest>,
        contract: &ModelContract,
    ) -> bool {
        packs
            .into_iter()
            .any(|pack| !matches!(self.rejection(pack, contract), Some(Rejection::Model(_))))
    }

    /// Why `pack` cannot serve `contract` here. `None` when it can.
    fn rejection(&self, pack: &PackManifest, contract: &ModelContract) -> Option<Rejection> {
        let serves = |declared: &[String], value: &str| declared.iter().any(|item| item == value);
        if !serves(&pack.formats, &contract.format) {
            return Some(Rejection::Model(format!(
                "does not serve format `{}`",
                contract.format
            )));
        }
        // A pack that lists no model types serves every type of its formats.
        if !pack.model_types.is_empty() && !serves(&pack.model_types, &contract.model_type) {
            return Some(Rejection::Model(format!(
                "does not serve model type `{}`",
                contract.model_type
            )));
        }
        if !serves(&pack.tasks, &contract.task) {
            return Some(Rejection::Model(format!(
                "does not serve task `{}`",
                contract.task
            )));
        }
        self.host_rejection(pack)
    }

    /// Why `pack` cannot run here, whatever it serves. `None` when it can.
    fn host_rejection(&self, pack: &PackManifest) -> Option<Rejection> {
        let profile = pack.accelerator_profile;
        if profile == AcceleratorProfile::Tensorrt && !self.accelerators.names(profile) {
            return Some(Rejection::Host(
                "is built for TensorRT, which serves only a package that names `tensorrt` among \
                 its providers"
                    .to_string(),
            ));
        }
        if self.accelerators.position(profile).is_none() {
            return Some(Rejection::Host(format!(
                "is built for {}, and the package asks for {}",
                profile.as_str(),
                self.accelerators.describe()
            )));
        }
        let needs = PackHostNeeds {
            platform: &pack.platform,
            architecture: &pack.architecture,
            accelerator_profile: profile.as_str(),
            minimum_cuda: pack.minimum_cuda.as_deref(),
            minimum_driver: pack.minimum_driver.as_deref(),
        };
        let fits_host = if built_for_cpu(pack) && self.on_accelerator() {
            // A pack built for the CPU is checked against the host without
            // its accelerator: it needs none.
            BackendTarget {
                accelerator: BackendAccelerator::Cpu,
                cuda_version: None,
                driver_version: None,
                ..self.target.clone()
            }
            .check_pack(&needs)
        } else if profile == AcceleratorProfile::Tensorrt
            && self.target.accelerator == BackendAccelerator::Cuda
        {
            // The package named TensorRT, and the pack brings its runtime:
            // a CUDA host runs it.
            BackendTarget {
                accelerator: BackendAccelerator::TensorRt,
                ..self.target.clone()
            }
            .check_pack(&needs)
        } else {
            self.target.check_pack(&needs)
        };
        if let Err(reason) = fits_host {
            return Some(Rejection::Host(reason));
        }
        match VersionReq::parse(&pack.compatible_kapsl) {
            Err(error) => {
                return Some(Rejection::Host(format!(
                    "invalid compatible_kapsl requirement `{}`: {error}",
                    pack.compatible_kapsl
                )));
            }
            Ok(requirement) if !requirement.matches(&self.runtime_version) => {
                return Some(Rejection::Host(format!(
                    "requires Kapsl `{}`, runtime is {}",
                    pack.compatible_kapsl, self.runtime_version
                )));
            }
            Ok(_) => {}
        }
        // The placement comes last: a pack refused for it alone runs on this
        // host in the placements the refusal names.
        let placement = self.placement?;
        let placements = pack_placements(pack);
        (!placements.contains(&placement)).then_some(Rejection::Placement(placements))
    }

    /// Whether the target has an accelerator.
    fn on_accelerator(&self) -> bool {
        self.target.accelerator != BackendAccelerator::Cpu
    }

    /// Where `pack`'s build stands in the package's order. Only compatible
    /// packs are ranked, and they all have a place.
    fn position(&self, pack: &PackManifest) -> usize {
        self.accelerators
            .position(pack.accelerator_profile)
            .unwrap_or(usize::MAX)
    }

    /// Best pack first.
    fn rank(&self, left: &PackManifest, right: &PackManifest) -> Ordering {
        self.position(left)
            .cmp(&self.position(right))
            .then_with(|| in_image(left).cmp(&in_image(right)))
            .then_with(|| right.priority.cmp(&left.priority))
            .then_with(|| compare_pack_versions(&right.pack_version, &left.pack_version))
            .then_with(|| left.backend.cmp(&right.backend))
            .then_with(|| left.profile.cmp(&right.profile))
    }

    /// Whether nothing the manifests declare ranks `pack` below `selected`.
    /// Only the package's order, whether a pack runs in a container image,
    /// and `priority` rank one backend against another.
    fn level(&self, pack: &PackManifest, selected: &PackManifest) -> bool {
        self.position(pack) == self.position(selected)
            && in_image(pack) == in_image(selected)
            && pack.priority == selected.priority
            && (pack.backend != selected.backend
                || compare_pack_versions(&pack.pack_version, &selected.pack_version)
                    == Ordering::Equal)
    }
}

fn identity(pack: &PackManifest) -> String {
    format!("{}/{}", pack.backend, pack.profile)
}

fn built_for_cpu(pack: &PackManifest) -> bool {
    pack.accelerator_profile == AcceleratorProfile::Cpu
}

/// Whether `pack` runs in the container image its manifest names.
fn in_image(pack: &PackManifest) -> bool {
    pack.container.is_some()
}

/// `placements` as a message lists them: `` `native` or `process` ``.
fn listed(placements: &[Placement]) -> String {
    let names: Vec<String> = placements
        .iter()
        .map(|placement| format!("`{}`", placement.as_str()))
        .collect();
    match names.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => "none".to_string(),
    }
}

/// How a message names the request.
fn asked(request: &BackendRequest, source: BackendSource) -> String {
    match (request.pack_id(), source) {
        (None, _) => "automatic backend selection".to_string(),
        (Some(id), BackendSource::LoadRequest) => {
            format!("the load request names backend `{id}`")
        }
        (Some(id), _) => format!("the package names backend `{id}`"),
    }
}

fn known_backends(packs: &[&PackManifest]) -> String {
    let mut backends: Vec<&str> = packs.iter().map(|pack| pack.backend.as_str()).collect();
    backends.sort_unstable();
    backends.dedup();
    if backends.is_empty() {
        "there are no backend packs".to_string()
    } else {
        format!("the backends are: {}", backends.join(", "))
    }
}

/// `reasons` as the end of a refusal. Nothing when there are none.
fn rejected_note(reasons: &[String]) -> String {
    if reasons.is_empty() {
        String::new()
    } else {
        format!("; rejected: {}", reasons.join("; "))
    }
}
