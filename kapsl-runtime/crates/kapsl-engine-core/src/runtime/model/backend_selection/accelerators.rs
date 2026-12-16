//! The accelerator builds a package asks to run on.

use kapsl_core::loader::Manifest;
use kapsl_pack_manifest::AcceleratorProfile;

/// The accelerator builds a package asks to run on, best first: its
/// `hardware_requirements.preferred_provider`, then its
/// `fallback_providers`.
///
/// A name that is not an accelerator build of a pack (`metal`, `coreml`) is
/// left out. An empty order asks for nothing, and the host decides.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AcceleratorPreference(Vec<AcceleratorProfile>);

impl AcceleratorPreference {
    /// The order the package of `manifest` declares.
    pub fn of(manifest: &Manifest) -> Self {
        let requirements = &manifest.hardware_requirements;
        let mut order = Vec::new();
        for name in requirements
            .preferred_provider
            .iter()
            .chain(&requirements.fallback_providers)
        {
            if let Some(profile) = accelerator_named(name) {
                if !order.contains(&profile) {
                    order.push(profile);
                }
            }
        }
        Self(order)
    }

    /// An order of the given builds.
    pub fn new(order: impl IntoIterator<Item = AcceleratorProfile>) -> Self {
        let mut deduplicated = Vec::new();
        for profile in order {
            if !deduplicated.contains(&profile) {
                deduplicated.push(profile);
            }
        }
        Self(deduplicated)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the package names `profile`.
    pub fn names(&self, profile: AcceleratorProfile) -> bool {
        self.0.contains(&profile)
    }

    /// Where a pack built for `profile` stands in the package's order, `0`
    /// first. Every build stands first when the package asks for nothing.
    /// `None` for a build the package does not ask for.
    pub(super) fn position(&self, profile: AcceleratorProfile) -> Option<usize> {
        if self.0.is_empty() {
            return Some(0);
        }
        self.0.iter().position(|named| *named == profile)
    }

    /// The order as a message lists it: `cpu, cuda`.
    pub(super) fn describe(&self) -> String {
        self.0
            .iter()
            .map(|profile| profile.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn accelerator_named(name: &str) -> Option<AcceleratorProfile> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cpu" => Some(AcceleratorProfile::Cpu),
        "cuda" => Some(AcceleratorProfile::Cuda),
        "tensorrt" => Some(AcceleratorProfile::Tensorrt),
        _ => None,
    }
}
