//! Text prompts that clients send as one string.

use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

/// The shape a backend gets for a text tensor that holds one string.
///
/// Backend contract v1 and the managed adapter protocol count a UTF-8 tensor
/// in bytes, but clients send a prompt as one string: shape `[1]` or
/// `[1, 1]`, as the Python SDK's examples do. Kapsl 0.3.2's llama.cpp host
/// took that, so the hosts pass such a tensor as `[1, byte_len]`, the shape
/// the OpenAI routes send. `None` for any other tensor, which is checked and
/// passed as it is.
pub fn one_string_text_shape(packet: &BinaryTensorPacket) -> Option<Vec<i64>> {
    if packet.dtype != TensorDtype::Utf8
        || packet.data.len() <= 1
        || packet.shape.iter().any(|&dim| dim != 1)
    {
        return None;
    }
    Some(vec![1, i64::try_from(packet.data.len()).ok()?])
}

#[cfg(test)]
mod tests {
    use super::one_string_text_shape;
    use kapsl_engine_api::{BinaryTensorPacket, TensorDtype};

    fn packet(shape: Vec<i64>, dtype: TensorDtype, data: &[u8]) -> BinaryTensorPacket {
        BinaryTensorPacket {
            shape,
            dtype,
            data: data.to_vec(),
        }
    }

    #[test]
    fn a_prompt_sent_as_one_string_is_passed_by_its_byte_length() {
        for shape in [vec![], vec![1], vec![1, 1]] {
            assert_eq!(
                one_string_text_shape(&packet(shape, TensorDtype::Utf8, b"Hello there")),
                Some(vec![1, 11])
            );
        }
    }

    #[test]
    fn other_tensors_keep_their_shape() {
        // Byte-length shapes, one byte, no bytes, other shapes and other types.
        for (shape, dtype, data) in [
            (vec![11], TensorDtype::Utf8, &b"Hello there"[..]),
            (vec![1, 11], TensorDtype::Utf8, b"Hello there"),
            (vec![1], TensorDtype::Utf8, b"x"),
            (vec![1], TensorDtype::Utf8, b""),
            (vec![2], TensorDtype::Utf8, b"Hello there"),
            (vec![1], TensorDtype::Uint8, b"Hello there"),
            (vec![1], TensorDtype::Float32, &[0; 8]),
        ] {
            assert_eq!(one_string_text_shape(&packet(shape, dtype, data)), None);
        }
    }
}
