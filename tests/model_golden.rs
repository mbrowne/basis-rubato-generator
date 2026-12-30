use rubato_generator::{Error, TempoModel};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ModelGolden {
    #[allow(dead_code)]
    source_score: String,
    source_onset_indices: Vec<usize>,
    #[allow(dead_code)]
    input_names: Vec<String>,
    basis: Vec<Vec<f32>>,
    expected_tempo: Vec<f64>,
}

fn model() -> TempoModel {
    TempoModel::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .expect("bundled model should load")
}

fn golden() -> ModelGolden {
    serde_json::from_str(include_str!("data/model_golden.json")).unwrap()
}

#[test]
fn matches_python_model_output() {
    let model = model();
    let golden = golden();
    assert_eq!(golden.basis.len(), 12);
    assert_eq!(golden.source_onset_indices.len(), 12);
    assert!(golden.basis.iter().all(|row| row.len() == 38));

    let actual = model.predict_tempo(&golden.basis).unwrap();
    assert_eq!(actual.len(), golden.expected_tempo.len());

    let mut max_error = 0.0_f64;
    for (onset, (actual, expected)) in actual.iter().zip(&golden.expected_tempo).enumerate() {
        let error = (*actual as f64 - expected).abs();
        max_error = max_error.max(error);
        assert!(
            error < 1e-5,
            "onset {onset}: Rust {actual} vs Python {expected} (error {error})"
        );
    }
    eprintln!("max absolute tempo error: {max_error:e}");
}

#[test]
fn empty_input_produces_empty_output() {
    assert!(model().predict_tempo(&[]).unwrap().is_empty());
}

#[test]
fn rejects_wrong_feature_width() {
    let error = model().predict_tempo(&[vec![0.0; 37]]).unwrap_err();
    assert!(matches!(error, Error::InvalidInput(message) if message.contains("37")));
}
