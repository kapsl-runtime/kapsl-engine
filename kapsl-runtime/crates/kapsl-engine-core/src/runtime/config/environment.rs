//! Environment access helpers shared across runtime configuration.

/// Read an environment variable and normalize blank values to `None`.
pub fn optional_env_var(name: &str) -> Option<String> {
    let value = std::env::var(name).ok()?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Read a boolean switch. An unset variable gives `default`; a set one is on
/// only for `1`, `true`, `yes` or `on` (any case, surrounding space ignored),
/// so any other value, an empty one included, turns the switch off.
pub fn env_switch(name: &str, default: bool) -> bool {
    std::env::var(name)
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(default)
}

/// Read a boolean switch that is off unless it is set to a true value.
pub fn env_flag(name: &str) -> bool {
    env_switch(name, false)
}
