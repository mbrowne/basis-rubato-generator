use rubato_generator::{decode_tempo, DEFAULT_BEAT_PERIOD_MEAN, DEFAULT_BEAT_PERIOD_STD};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct TempoGolden {
    beat_period_mean: f64,
    beat_period_std: f64,
    notes: Vec<GoldenNote>,
    onset_predictions: Vec<f32>,
    expected_notes: Vec<ExpectedNote>,
}

#[derive(Debug, Deserialize)]
struct GoldenNote {
    pitch: u8,
    onset: f64,
    duration: f64,
}

#[derive(Debug, Deserialize)]
struct ExpectedNote {
    pitch: u8,
    onset: f64,
    duration: f64,
    #[allow(dead_code)]
    velocity: u8,
}

#[test]
fn matches_python_tempo_decode() {
    let golden: TempoGolden = serde_json::from_str(include_str!("data/tempo_golden.json")).unwrap();
    assert_eq!(golden.beat_period_mean, DEFAULT_BEAT_PERIOD_MEAN);
    assert_eq!(golden.beat_period_std, DEFAULT_BEAT_PERIOD_STD);
    assert_eq!(golden.notes.len(), golden.expected_notes.len());

    let onsets: Vec<f64> = golden.notes.iter().map(|note| note.onset).collect();
    let durations: Vec<f64> = golden.notes.iter().map(|note| note.duration).collect();
    let performance = decode_tempo(&onsets, &durations, &golden.onset_predictions).unwrap();

    assert_eq!(performance.notes.len(), golden.notes.len());
    assert_eq!(performance.tempo.onsets, vec![0.0, 8.0, 10.0]);
    assert_eq!(performance.tempo.beat_periods.len(), 3);

    let mut max_onset_error = 0.0_f64;
    let mut max_duration_error = 0.0_f64;
    for (index, (actual, expected)) in performance
        .notes
        .iter()
        .zip(&golden.expected_notes)
        .enumerate()
    {
        assert_eq!(golden.notes[index].pitch, expected.pitch);
        let onset_error = (actual.onset - expected.onset).abs();
        let duration_error = (actual.duration - expected.duration).abs();
        max_onset_error = max_onset_error.max(onset_error);
        max_duration_error = max_duration_error.max(duration_error);
        assert!(
            onset_error < 1e-9,
            "note {index}: onset Rust {} vs Python {} (error {onset_error})",
            actual.onset,
            expected.onset
        );
        assert!(
            duration_error < 1e-9,
            "note {index}: duration Rust {} vs Python {} (error {duration_error})",
            actual.duration,
            expected.duration
        );
    }
    eprintln!("max onset error {max_onset_error:e}, max duration error {max_duration_error:e}");
}

#[test]
fn empty_score_decodes_to_empty_performance() {
    let performance = decode_tempo(&[], &[], &[]).unwrap();
    assert!(performance.notes.is_empty());
    assert!(performance.tempo.onsets.is_empty());
    assert!(performance.tempo.beat_periods.is_empty());
}
