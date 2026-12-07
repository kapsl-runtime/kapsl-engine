use crate::transport::http::infer_adapter::error::InferResult;
use crate::transport::http::infer_adapter::registry::{
    default_request_adapter_registry, RequestAdapterRegistry,
};
use crate::transport::http::infer_adapter::{
    parse_inference_request_with_registry, ModelRequestAdapter,
};
use base64::Engine as _;
use image::{DynamicImage, ImageFormat, RgbImage};
use kapsl_engine_api::{BinaryTensorPacket, InferenceRequest, TensorDtype};
use serde_json::json;
use std::io::Cursor;

fn png_base64_1x1_rgb(r: u8, g: u8, b: u8) -> String {
    let image = RgbImage::from_raw(1, 1, vec![r, g, b]).expect("valid 1x1 rgb image");
    let mut cursor = Cursor::new(Vec::<u8>::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut cursor, ImageFormat::Png)
        .expect("encode png");
    base64::engine::general_purpose::STANDARD.encode(cursor.into_inner())
}

#[test]
fn test_parse_tensor_payload_still_supported() {
    let payload = json!({
        "input": {
            "shape": [1, 1, 1, 1],
            "dtype": "float32",
            "data": [0, 0, 128, 63]
        }
    });
    let registry = default_request_adapter_registry();
    let request = parse_inference_request_with_registry(payload, "onnx", &registry)
        .expect("tensor payload parses");
    assert_eq!(request.input.shape, vec![1, 1, 1, 1]);
    assert_eq!(request.input.dtype, TensorDtype::Float32);
    assert_eq!(request.input.data.len(), 4);
}

#[test]
fn test_parse_media_image_payload_to_float32_nchw() {
    let payload = json!({
        "media": {
            "kind": "image",
            "base64": png_base64_1x1_rgb(255, 0, 0)
        },
        "tensor_options": {
            "dtype": "float32",
            "layout": "nchw",
            "channels": "rgb",
            "normalize": "zero_to_one"
        }
    });

    let registry = default_request_adapter_registry();
    let request = parse_inference_request_with_registry(payload, "onnx", &registry)
        .expect("media payload parses");
    assert_eq!(request.input.shape, vec![1, 3, 1, 1]);
    assert_eq!(request.input.dtype, TensorDtype::Float32);

    let values: Vec<f32> = request
        .input
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(values, vec![1.0, 0.0, 0.0]);
}

#[test]
fn test_parse_media_image_with_additional_media_inputs() {
    let payload = json!({
        "media": {
            "kind": "image",
            "base64": png_base64_1x1_rgb(0, 255, 0)
        },
        "additional_media_inputs": [
            {
                "name": "aux_image",
                "media": {
                    "kind": "image",
                    "base64": png_base64_1x1_rgb(0, 0, 255)
                }
            }
        ],
        "tensor_options": {
            "dtype": "uint8",
            "layout": "nhwc",
            "channels": "rgb",
            "normalize": "none"
        }
    });

    let registry = default_request_adapter_registry();
    let request = parse_inference_request_with_registry(payload, "onnx", &registry)
        .expect("media payload parses");
    assert_eq!(request.input.shape, vec![1, 1, 1, 3]);
    assert_eq!(request.additional_inputs.len(), 1);
    assert_eq!(request.additional_inputs[0].name, "aux_image");
    assert_eq!(request.additional_inputs[0].tensor.shape, vec![1, 1, 1, 3]);
    assert_eq!(
        request.additional_inputs[0].tensor.dtype,
        TensorDtype::Uint8
    );
}

struct DummyFrameworkAdapter;

impl ModelRequestAdapter for DummyFrameworkAdapter {
    fn name(&self) -> &'static str {
        "dummy_framework"
    }

    fn supported_frameworks(&self) -> &'static [&'static str] {
        &["dummy-framework"]
    }

    fn supports_payload(&self, payload: &serde_json::Value) -> bool {
        payload.get("dummy").is_some()
    }

    fn adapt(&self, _payload: serde_json::Value) -> InferResult<InferenceRequest> {
        Ok(InferenceRequest::new(BinaryTensorPacket {
            shape: vec![1],
            dtype: TensorDtype::Uint8,
            data: vec![7],
        }))
    }
}

#[test]
fn test_adapter_registry_routes_framework_specific_adapter() {
    let mut registry = RequestAdapterRegistry::new();
    registry.register(Box::new(DummyFrameworkAdapter));
    let request = parse_inference_request_with_registry(
        json!({ "dummy": true }),
        "dummy-framework",
        &registry,
    )
    .expect("framework-specific adapter should parse payload");
    assert_eq!(request.input.shape, vec![1]);
    assert_eq!(request.input.dtype, TensorDtype::Uint8);
    assert_eq!(request.input.data, vec![7]);
}

#[test]
fn test_adapter_registry_rejects_framework_mismatch() {
    let mut registry = RequestAdapterRegistry::new();
    registry.register(Box::new(DummyFrameworkAdapter));
    let err = parse_inference_request_with_registry(
        json!({ "dummy": true }),
        "other-framework",
        &registry,
    )
    .expect_err("framework mismatch must fail");
    assert!(err
        .to_string()
        .contains("No infer adapter supports framework"));
}

#[test]
fn the_native_route_carries_min_tokens_to_the_request_metadata() {
    // Run 9, check l: the exact body the harness posted to /api/models/<id>/infer.
    let prompt = "What is 5 times 3?";
    let payload = json!({
        "input": {
            "shape": [prompt.len()],
            "dtype": "string",
            "data": prompt.as_bytes(),
        },
        "max_tokens": 64,
        "min_tokens": 20,
        "temperature": 0
    });
    let registry = default_request_adapter_registry();
    let request =
        parse_inference_request_with_registry(payload, "gguf", &registry).expect("payload parses");
    let metadata = request
        .metadata
        .expect("generation parameters become metadata");
    assert_eq!(metadata.max_new_tokens, Some(64));
    assert_eq!(metadata.min_new_tokens, Some(20));
    assert_eq!(metadata.temperature, Some(0.0));
}

#[test]
fn min_new_tokens_is_accepted_under_its_other_name() {
    let payload = json!({
        "input": {"shape": [2], "dtype": "string", "data": [104, 105]},
        "min_new_tokens": 7
    });
    let registry = default_request_adapter_registry();
    let request =
        parse_inference_request_with_registry(payload, "gguf", &registry).expect("payload parses");
    assert_eq!(request.metadata.unwrap().min_new_tokens, Some(7));
}
