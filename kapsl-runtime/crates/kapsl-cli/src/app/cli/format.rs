//! Quantities as the command line prints them. Files and memory use
//! different units on purpose: file and transfer sizes in binary units, the
//! way file managers show them; memory in decimal GB, the way the runtime's
//! memory figures and GPU tools report it.

/// A file or transfer size: `512B`, `2KB`, `1.5MB`, `3.2GB`. One decimal,
/// dropped when it would be `.0`.
pub(super) fn format_file_size(bytes: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit_index = 0usize;
    while value >= 1024.0 && unit_index + 1 < units.len() {
        value /= 1024.0;
        unit_index += 1;
    }
    if unit_index == 0 {
        format!("{}{}", bytes, units[unit_index])
    } else if (value - value.round()).abs() < 0.05 {
        format!("{:.0}{}", value, units[unit_index])
    } else {
        format!("{:.1}{}", value, units[unit_index])
    }
}

/// Memory in decimal units: 980_000_000 -> "0.98 GB", below 0.1 GB -> "42 MB".
pub(super) fn format_memory(bytes: usize) -> String {
    if bytes >= 100_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", (bytes as f64 / 1e6).round() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::{format_file_size, format_memory};

    #[test]
    fn file_sizes_use_binary_units_with_at_most_one_decimal() {
        assert_eq!(format_file_size(512), "512B");
        assert_eq!(format_file_size(2048), "2KB");
        assert_eq!(format_file_size(1_572_864), "1.5MB");
        assert_eq!(format_file_size(3_435_973_837), "3.2GB");
    }

    #[test]
    fn memory_is_formatted_in_decimal_units() {
        assert_eq!(format_memory(980_000_000), "0.98 GB");
        assert_eq!(format_memory(2_450_000_000), "2.45 GB");
        assert_eq!(format_memory(42_000_000), "42 MB");
    }
}
