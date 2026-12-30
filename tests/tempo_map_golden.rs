use rubato_generator::tempo_map::TempoMap;
use rubato_generator::{Score, TempoRenderer};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Golden {
    expected_notes: Vec<ExpectedNote>,
}

#[derive(Debug, Deserialize)]
struct ExpectedNote {
    pitch: u8,
    onset: f64,
    duration: f64,
}

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

fn check_end_to_end(fixture: &str, golden_json: &str) {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture).unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let golden: Golden = serde_json::from_str(golden_json).unwrap();
    assert_eq!(performance.notes.len(), golden.expected_notes.len());

    // Python's PerformanceCodec sorts by onset and then pitch.
    let mut order: Vec<usize> = (0..score.notes.len()).collect();
    order.sort_by(|&left, &right| {
        score.notes[left]
            .onset_beats
            .partial_cmp(&score.notes[right].onset_beats)
            .unwrap()
            .then(score.notes[left].pitch.cmp(&score.notes[right].pitch))
    });

    let mut max_onset_error = 0.0_f64;
    let mut max_duration_error = 0.0_f64;
    for (expected_index, &note_index) in order.iter().enumerate() {
        let actual = performance.notes[note_index];
        let expected = &golden.expected_notes[expected_index];
        assert_eq!(score.notes[note_index].pitch, expected.pitch);
        let onset_error = (actual.onset - expected.onset).abs();
        let duration_error = (actual.duration - expected.duration).abs();
        max_onset_error = max_onset_error.max(onset_error);
        max_duration_error = max_duration_error.max(duration_error);
        assert!(
            onset_error < 1e-4,
            "note {expected_index}: onset Rust {} vs Python {} (error {onset_error})",
            actual.onset,
            expected.onset
        );
        assert!(
            duration_error < 1e-4,
            "note {expected_index}: duration Rust {} vs Python {} (error {duration_error})",
            actual.duration,
            expected.duration
        );
    }
    eprintln!("max onset error {max_onset_error:e}, max duration error {max_duration_error:e}");
}

#[test]
fn matches_python_end_to_end_for_string_quartet() {
    check_end_to_end(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/string-quartet.musicxml"
        ),
        include_str!("data/score_golden.json"),
    );
}

#[test]
fn matches_python_end_to_end_for_synthetic_directions() {
    check_end_to_end(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/synthetic-directions.musicxml"
        ),
        include_str!("data/synthetic_score_golden.json"),
    );
}

#[test]
fn builds_sections_at_tempo_directions() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let tempo_map = TempoMap::new(&score, &performance, 480);

    let starts: Vec<f64> = tempo_map
        .sections
        .iter()
        .map(|section| section.start_quarter)
        .collect();
    assert_eq!(starts, vec![0.0, 3.0, 5.0]);
    assert_eq!(tempo_map.sections.last().unwrap().end_quarter, 11.0);

    for section in &tempo_map.sections {
        let expected_mpq = ((section.end_seconds - section.start_seconds)
            / (section.end_quarter - section.start_quarter)
            * 1_000_000.0)
            .round()
            .clamp(1.0, 0xFF_FFFF as f64) as u32;
        assert_eq!(section.microseconds_per_quarter, expected_mpq);
        let playback_seconds = section.microseconds_per_quarter as f64 / 1_000_000.0
            * (section.end_quarter - section.start_quarter);
        assert!((playback_seconds - (section.end_seconds - section.start_seconds)).abs() < 1e-5);
        assert!(section.microseconds_per_quarter > 0);
        assert!(section.microseconds_per_quarter <= 0xFF_FFFF);
    }
}

#[test]
fn single_section_when_no_tempo_directions() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/string-quartet.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let tempo_map = TempoMap::new(&score, &performance, 480);
    assert_eq!(tempo_map.sections.len(), 1);
    assert_eq!(tempo_map.sections[0].start_quarter, 0.0);
    assert_eq!(tempo_map.sections[0].end_quarter, score.end_quarter);
}

#[test]
fn note_off_never_precedes_note_on_across_sections() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let tempo_map = TempoMap::new(&score, &performance, 480);

    for (index, note) in score.notes.iter().enumerate() {
        let timing = performance.notes[index];
        let on = tempo_map.event_tick(note.start, timing.onset);
        let off = tempo_map.event_tick(note.start + note.duration, timing.onset + timing.duration);
        assert!(
            off >= on,
            "note {index}: off tick {off} precedes on tick {on}"
        );
    }
}

#[test]
fn seconds_at_beat_extends_with_endpoint_periods() {
    let performance =
        rubato_generator::decode_tempo(&[0.0, 1.0, 2.0], &[1.0, 1.0, 1.0], &[0.0, 0.0, 0.0])
            .unwrap();
    let period = rubato_generator::rescale_beat_period(0.0);
    assert!((performance.seconds_at_beat(-1.0) + period).abs() < 1e-12);
    assert!(performance.seconds_at_beat(0.0).abs() < 1e-12);
    assert!((performance.seconds_at_beat(0.5) - 0.5 * period).abs() < 1e-12);
    assert!((performance.seconds_at_beat(2.0) - 2.0 * period).abs() < 1e-12);
    assert!((performance.seconds_at_beat(3.0) - 3.0 * period).abs() < 1e-12);
}
