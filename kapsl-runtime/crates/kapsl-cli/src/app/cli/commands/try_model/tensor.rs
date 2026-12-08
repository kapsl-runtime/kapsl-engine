//! Raw output tensors from `POST /api/models/{id}/infer`, in a form a person
//! can read.

use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

/// Values of a numeric tensor shown in its summary.
const SHOWN_VALUES: usize = 6;

pub(super) fn parse_packet(body: &str) -> Result<BinaryTensorPacket, String> {
    serde_json::from_str(body).map_err(|error| format!("output tensor: {error}"))
}

/// The tensor's values as `f64`, or `None` for a UTF-8 tensor.
pub(super) fn numeric_values(packet: &BinaryTensorPacket) -> Option<Vec<f64>> {
    let data = &packet.data;
    let values = match packet.dtype {
        TensorDtype::Float32 => data
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        TensorDtype::Float64 => data
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect(),
        TensorDtype::Float16 => data
            .chunks_exact(2)
            .map(|b| f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]]))))
            .collect(),
        TensorDtype::Int32 => data
            .chunks_exact(4)
            .map(|b| f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        TensorDtype::Int64 => data
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64)
            .collect(),
        TensorDtype::Uint8 => data.iter().map(|byte| f64::from(*byte)).collect(),
        TensorDtype::Utf8 => return None,
    };
    Some(values)
}

/// The rows of a 2-D float tensor (or the one row of a 1-D one).
pub(super) fn float_rows(packet: &BinaryTensorPacket) -> Result<Vec<Vec<f32>>, String> {
    let values = numeric_values(packet)
        .ok_or_else(|| "the model returned text where scores were expected".to_string())?;
    let columns = match packet.shape.as_slice() {
        [columns] | [_, columns] => usize::try_from(*columns).unwrap_or(0),
        shape => {
            return Err(format!(
                "expected scores of shape [n] or [rows, n], got {shape:?}"
            ))
        }
    };
    if columns == 0 || values.len() % columns != 0 {
        return Err(format!(
            "{} values do not fill rows of {columns}",
            values.len()
        ));
    }
    Ok(values
        .chunks_exact(columns)
        .map(|row| row.iter().map(|value| *value as f32).collect())
        .collect())
}

/// One line per tensor: dtype, shape, the first values and where the
/// largest is; a UTF-8 tensor is its text.
pub(super) fn render(packet: &BinaryTensorPacket) -> String {
    let shape = format!(
        "[{}]",
        packet
            .shape
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    let Some(values) = numeric_values(packet) else {
        return format!(
            "{} {shape}\n{}",
            packet.dtype.as_str(),
            String::from_utf8_lossy(&packet.data)
        );
    };
    let mut shown = values
        .iter()
        .take(SHOWN_VALUES)
        .map(|value| format_value(*value, packet.dtype))
        .collect::<Vec<_>>()
        .join(" ");
    if values.len() > SHOWN_VALUES {
        shown.push_str(" …");
    }
    let largest = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, value)| format!(" · max {} at {index}", format_value(*value, packet.dtype)))
        .unwrap_or_default();
    format!(
        "{} {shape} · {} values · {shown}{largest}",
        packet.dtype.as_str(),
        values.len()
    )
}

fn format_value(value: f64, dtype: TensorDtype) -> String {
    match dtype {
        TensorDtype::Int32 | TensorDtype::Int64 | TensorDtype::Uint8 => format!("{value}"),
        _ => format!("{value:.4}"),
    }
}

/// IEEE 754 half precision to single precision.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => (mantissa as f32) * 2.0_f32.powi(-24),
        0x1f if mantissa == 0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => f32::from_bits((u32::from(exponent) + 112) << 23 | mantissa << 13),
    };
    f32::from_bits(magnitude.to_bits() | sign)
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, float_rows, parse_packet, render};
    use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

    fn floats(shape: Vec<i64>, values: &[f32]) -> BinaryTensorPacket {
        BinaryTensorPacket {
            shape,
            dtype: TensorDtype::Float32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn the_runtime_json_parses_into_a_packet() {
        // [0.5, 1.0] as float32, base64.
        let body = r#"{"shape":[1,2],"dtype":"float32","data_base64":"AAAAPwAAgD8="}"#;
        let packet = parse_packet(body).unwrap();
        assert_eq!(float_rows(&packet).unwrap(), vec![vec![0.5, 1.0]]);
    }

    #[test]
    fn numbers_render_with_shape_first_values_and_the_largest() {
        let packet = floats(vec![1, 8], &[0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 0.3, 0.4]);
        assert_eq!(
            render(&packet),
            "float32 [1, 8] · 8 values · 0.1000 0.2000 0.9000 0.0000 0.0000 0.0000 … · max 0.9000 at 2"
        );
        let ids = BinaryTensorPacket {
            shape: vec![2],
            dtype: TensorDtype::Int32,
            data: [7_i32, 3].iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        assert_eq!(render(&ids), "int32 [2] · 2 values · 7 3 · max 7 at 0");
        let text = BinaryTensorPacket {
            shape: vec![5],
            dtype: TensorDtype::Utf8,
            data: b"hello".to_vec(),
        };
        // The runtime's name for the UTF-8 dtype.
        assert_eq!(render(&text), "string [5]\nhello");
    }

    #[test]
    fn rows_need_a_matrix_of_floats() {
        assert_eq!(
            float_rows(&floats(vec![2, 2], &[1.0, 2.0, 3.0, 4.0])).unwrap(),
            vec![vec![1.0, 2.0], vec![3.0, 4.0]]
        );
        assert!(float_rows(&floats(vec![1, 2, 2], &[0.0; 4])).is_err());
        assert!(float_rows(&floats(vec![3], &[0.0; 4])).is_err());
    }

    #[test]
    fn half_precision_decodes() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
}
