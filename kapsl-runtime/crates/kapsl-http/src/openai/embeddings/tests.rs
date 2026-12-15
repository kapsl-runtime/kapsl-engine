use crate::openai::embeddings::{
    apply_dimensions, build_inference_requests, encoded_embedding, is_text_input_contract,
    text_contract_inputs, validate_token_limits, AuxiliaryInput, AuxiliaryInputKind,
    EmbeddingEncoding, EmbeddingModelContract, ParsedEmbeddingInput, MAX_TOKENS_PER_INPUT,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use kapsl_engine_api::{BinaryTensorPacket, EngineModelInfo, TensorDtype};

#[test]
fn parses_all_openai_input_shapes() {
    assert_eq!(
        ParsedEmbeddingInput::parse(&serde_json::json!("hello")).unwrap(),
        ParsedEmbeddingInput::Text(vec!["hello".to_string()])
    );
    assert_eq!(
        ParsedEmbeddingInput::parse(&serde_json::json!(["hello", "world"])).unwrap(),
        ParsedEmbeddingInput::Text(vec!["hello".to_string(), "world".to_string()])
    );
    assert_eq!(
        ParsedEmbeddingInput::parse(&serde_json::json!([1, 2, 3])).unwrap(),
        ParsedEmbeddingInput::Tokens(vec![vec![1, 2, 3]])
    );
    assert_eq!(
        ParsedEmbeddingInput::parse(&serde_json::json!([[1, 2], [3]])).unwrap(),
        ParsedEmbeddingInput::Tokens(vec![vec![1, 2], vec![3]])
    );
}

#[test]
fn rejects_mixed_and_empty_inputs() {
    assert!(ParsedEmbeddingInput::parse(&serde_json::json!([])).is_err());
    assert!(ParsedEmbeddingInput::parse(&serde_json::json!(["text", 1])).is_err());
    assert!(ParsedEmbeddingInput::parse(&serde_json::json!([[1], []])).is_err());
    assert!(ParsedEmbeddingInput::parse(&serde_json::json!([-1])).is_err());
}

#[test]
fn dimensions_truncate_and_renormalize() {
    let mut values = vec![3.0, 4.0, 12.0];
    apply_dimensions(&mut values, Some(2)).unwrap();
    assert_eq!(values, vec![0.6, 0.8]);
}

#[test]
fn base64_is_little_endian_float32() {
    let encoded = encoded_embedding(&[1.0, -2.5], EmbeddingEncoding::Base64)
        .as_str()
        .unwrap()
        .to_string();
    let bytes = BASE64.decode(encoded).unwrap();
    assert_eq!(&bytes[..4], &1.0f32.to_le_bytes());
    assert_eq!(&bytes[4..], &(-2.5f32).to_le_bytes());
}

#[test]
fn fixed_sequence_inputs_are_padded_and_masked() {
    let contract = EmbeddingModelContract {
        input_dtype: TensorDtype::Int64,
        fixed_sequence_length: Some(4),
        native_output_dimensions: Some(3),
        auxiliary_inputs: vec![AuxiliaryInput {
            name: "attention_mask".to_string(),
            dtype: TensorDtype::Int64,
            kind: AuxiliaryInputKind::AttentionMask,
        }],
    };

    let requests =
        build_inference_requests(vec![vec![5, 6]], Some(0), &contract, Some("session")).unwrap();
    let request = &requests[0];
    let decode_i64 = |packet: &BinaryTensorPacket| {
        packet
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_ne_bytes(*bytes))
            .collect::<Vec<_>>()
    };

    assert_eq!(request.input.shape, vec![1, 4]);
    assert_eq!(decode_i64(&request.input), vec![5, 6, 0, 0]);
    assert_eq!(request.session_id.as_deref(), Some("session"));
    assert_eq!(
        decode_i64(&request.additional_inputs[0].tensor),
        vec![1, 1, 0, 0]
    );
}

#[test]
fn token_limits_are_checked_before_inference() {
    let too_long = vec![vec![0; MAX_TOKENS_PER_INPUT + 1]];
    let error = validate_token_limits(&too_long, None, None).unwrap_err();
    assert!(error.contains("at most 8192"));
}

fn model_info(input_name: &str, input_dtype: &str) -> EngineModelInfo {
    EngineModelInfo {
        input_names: vec![input_name.to_string()],
        output_names: vec!["embeddings".to_string()],
        input_shapes: vec![vec![-1]],
        output_shapes: vec![vec![-1, 384]],
        input_dtypes: vec![input_dtype.to_string()],
        output_dtypes: vec!["float32".to_string()],
        framework: Some("gguf".to_string()),
        model_version: None,
        peak_concurrency: Some(1),
    }
}

#[test]
fn gguf_text_contract_is_detected_from_the_engine_contract() {
    assert!(is_text_input_contract(&model_info("text", "string")));
    assert!(is_text_input_contract(&model_info("text", "utf8")));
    // ONNX text encoders take token IDs from the package tokenizer.
    assert!(!is_text_input_contract(&model_info("input_ids", "int64")));
    assert!(!is_text_input_contract(&model_info("text", "uint8")));
}

#[test]
fn text_contract_sends_one_utf8_tensor_per_input() {
    let (inputs, tokens) = text_contract_inputs(ParsedEmbeddingInput::Text(vec![
        "hello".to_string(),
        "wörld".to_string(),
    ]))
    .unwrap();
    assert_eq!(tokens, 0, "text is tokenized inside the engine");
    assert_eq!(inputs.len(), 2);
    assert_eq!(inputs[0].dtype, TensorDtype::Utf8);
    assert_eq!(inputs[0].data, b"hello");
    assert_eq!(inputs[1].shape, vec!["wörld".len() as i64]);
}

#[test]
fn text_contract_counts_and_bounds_token_inputs() {
    let (inputs, tokens) = text_contract_inputs(ParsedEmbeddingInput::Tokens(vec![
        vec![101, 7, 102],
        vec![5],
    ]))
    .unwrap();
    assert_eq!(tokens, 4);
    assert_eq!(inputs[0].dtype, TensorDtype::Int32);
    assert_eq!(inputs[0].shape, vec![3]);

    let error = text_contract_inputs(ParsedEmbeddingInput::Tokens(vec![vec![
        1;
        MAX_TOKENS_PER_INPUT
            + 1
    ]]))
    .unwrap_err();
    assert!(error.contains("at most"), "{error}");
}
