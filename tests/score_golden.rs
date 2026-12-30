use rubato_generator::score::{LoudnessDirectionKind, Score, TempoDirectionKind};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Golden {
    score_notes: Vec<GoldenNote>,
    measures: Vec<GoldenMeasure>,
    time_signatures: Vec<GoldenTimeSignature>,
    tempo_directions: Vec<GoldenTempoDirection>,
    loudness_directions: Vec<GoldenLoudnessDirection>,
    slurs: Vec<GoldenSlur>,
    fermatas: Vec<f64>,
    end_quarter: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenNote {
    pitch: u8,
    start: f64,
    duration: f64,
    onset_beats: f64,
    duration_beats: f64,
    voice: String,
    staff: u8,
    measure: usize,
    accent: bool,
    staccato: bool,
    fermata: bool,
    tie_resolved: bool,
}

#[derive(Debug, Deserialize)]
struct GoldenMeasure {
    number: String,
    index: usize,
    start: f64,
    end: f64,
}

#[derive(Debug, Deserialize)]
struct GoldenTimeSignature {
    start: f64,
    beats: u32,
    beat_type: u32,
}

#[derive(Debug, Deserialize)]
struct GoldenTempoDirection {
    kind: String,
    start: f64,
    end: Option<f64>,
    text: String,
}

#[derive(Debug, Deserialize)]
struct GoldenLoudnessDirection {
    kind: String,
    start: f64,
    end: Option<f64>,
    text: String,
}

#[derive(Debug, Deserialize)]
struct GoldenSlur {
    start: f64,
    end: Option<f64>,
}

fn close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{context}: Rust {actual} vs Python {expected} (error {})",
        (actual - expected).abs()
    );
}

fn check_fixture(fixture: &str, golden_json: &str) {
    let score = Score::load_musicxml(fixture).unwrap();
    let golden: Golden = serde_json::from_str(golden_json).unwrap();

    assert_eq!(score.notes.len(), golden.score_notes.len());
    for (index, (actual, expected)) in score.notes.iter().zip(&golden.score_notes).enumerate() {
        let context = format!("note {index} (pitch {})", expected.pitch);
        assert_eq!(actual.pitch, expected.pitch, "{context}");
        close(actual.start, expected.start, 1e-9, &context);
        close(actual.duration, expected.duration, 1e-9, &context);
        close(
            actual.onset_beats,
            expected.onset_beats,
            1e-9,
            &format!("{context} onset_beats"),
        );
        close(
            actual.duration_beats,
            expected.duration_beats,
            1e-9,
            &format!("{context} duration_beats"),
        );
        assert_eq!(actual.voice, expected.voice, "{context}");
        assert_eq!(actual.staff, Some(expected.staff), "{context}");
        assert_eq!(actual.measure, expected.measure, "{context}");
        assert_eq!(actual.accent, expected.accent, "{context} accent");
        assert_eq!(actual.staccato, expected.staccato, "{context} staccato");
        assert_eq!(actual.fermata, expected.fermata, "{context} fermata");
        assert_eq!(
            actual.tie_resolved, expected.tie_resolved,
            "{context} tie_resolved"
        );
    }

    assert_eq!(score.measures.len(), golden.measures.len());
    for (actual, expected) in score.measures.iter().zip(&golden.measures) {
        let context = format!("measure {}", expected.index);
        assert_eq!(actual.number, expected.number, "{context}");
        assert_eq!(actual.index, expected.index, "{context}");
        close(actual.start, expected.start, 1e-9, &context);
        close(actual.end, expected.end, 1e-9, &context);
    }

    assert_eq!(score.time_signatures.len(), golden.time_signatures.len());
    for (index, (actual, expected)) in score
        .time_signatures
        .iter()
        .zip(&golden.time_signatures)
        .enumerate()
    {
        let context = format!("time signature {index}");
        close(actual.start, expected.start, 1e-9, &context);
        assert_eq!(actual.beats, expected.beats, "{context}");
        assert_eq!(actual.beat_type, expected.beat_type, "{context}");
        let expected_measure = golden
            .measures
            .iter()
            .rposition(|measure| measure.start <= expected.start)
            .unwrap();
        assert_eq!(actual.measure, expected_measure, "{context}");
    }

    // Partitura does not import numeric metronome marks as tempo directions,
    // while the renderer keeps them for section boundaries.
    let mut actual_tempo: Vec<_> = score
        .tempo_directions
        .iter()
        .filter(|direction| direction.kind != TempoDirectionKind::Numeric)
        .map(|direction| {
            (
                direction.start,
                direction.end,
                direction.text.as_str(),
                direction.kind,
            )
        })
        .collect();
    let mut expected_tempo: Vec<_> = golden
        .tempo_directions
        .iter()
        .map(|direction| {
            let kind = match direction.kind.as_str() {
                "ConstantTempoDirection" => TempoDirectionKind::Constant,
                "IncreasingTempoDirection" => TempoDirectionKind::Increasing,
                "DecreasingTempoDirection" => TempoDirectionKind::Decreasing,
                "ResetTempoDirection" => TempoDirectionKind::Reset,
                other => panic!("unknown tempo direction kind {other}"),
            };
            (
                direction.start,
                direction.end,
                direction.text.as_str(),
                kind,
            )
        })
        .collect();
    actual_tempo.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(b.2)));
    expected_tempo.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(b.2)));
    assert_eq!(actual_tempo.len(), expected_tempo.len());
    for (actual, expected) in actual_tempo.iter().zip(&expected_tempo) {
        close(actual.0, expected.0, 1e-9, "tempo direction start");
        match (actual.1, expected.1) {
            (Some(actual), Some(expected)) => close(actual, expected, 1e-9, "tempo direction end"),
            (None, None) => {}
            _ => panic!("tempo direction end mismatch: {actual:?} vs {expected:?}"),
        }
        assert_eq!(actual.2, expected.2, "tempo direction text");
        assert_eq!(actual.3, expected.3, "tempo direction kind");
    }

    let mut actual_loudness: Vec<_> = score
        .loudness_directions
        .iter()
        .map(|direction| {
            (
                direction.start,
                direction.end,
                direction.text.as_str(),
                direction.kind,
            )
        })
        .collect();
    let mut expected_loudness: Vec<_> = golden
        .loudness_directions
        .iter()
        .map(|direction| {
            let kind = match direction.kind.as_str() {
                "ConstantLoudnessDirection" => LoudnessDirectionKind::Constant,
                "ImpulsiveLoudnessDirection" => LoudnessDirectionKind::Impulsive,
                "IncreasingLoudnessDirection" => LoudnessDirectionKind::Increasing,
                "DecreasingLoudnessDirection" => LoudnessDirectionKind::Decreasing,
                other => panic!("unknown loudness direction kind {other}"),
            };
            (
                direction.start,
                direction.end,
                direction.text.as_str(),
                kind,
            )
        })
        .collect();
    actual_loudness.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(b.2)));
    expected_loudness.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.2.cmp(b.2)));
    assert_eq!(actual_loudness.len(), expected_loudness.len());
    for (actual, expected) in actual_loudness.iter().zip(&expected_loudness) {
        close(actual.0, expected.0, 1e-9, "loudness direction start");
        match (actual.1, expected.1) {
            (Some(actual), Some(expected)) => {
                close(actual, expected, 1e-9, "loudness direction end")
            }
            (None, None) => {}
            _ => panic!("loudness direction end mismatch: {actual:?} vs {expected:?}"),
        }
        assert_eq!(actual.2, expected.2, "loudness direction text");
        assert_eq!(actual.3, expected.3, "loudness direction kind");
    }

    assert_eq!(score.slurs.len(), golden.slurs.len());
    for (index, (actual, expected)) in score.slurs.iter().zip(&golden.slurs).enumerate() {
        let context = format!("slur {index}");
        close(actual.start, expected.start, 1e-9, &context);
        match (actual.end, expected.end) {
            (Some(actual), Some(expected)) => close(actual, expected, 1e-9, &context),
            (None, None) => {}
            _ => panic!("slur end mismatch: {actual:?} vs {expected:?}"),
        }
    }

    assert_eq!(score.fermatas.len(), golden.fermatas.len());
    for (actual, expected) in score.fermatas.iter().zip(&golden.fermatas) {
        close(*actual, *expected, 1e-9, "fermata");
    }
    close(score.end_quarter, golden.end_quarter, 1e-9, "end_quarter");
}

#[test]
fn matches_python_score_for_string_quartet() {
    check_fixture(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/string-quartet.musicxml"
        ),
        include_str!("data/score_golden.json"),
    );
}

#[test]
fn matches_python_score_for_synthetic_directions() {
    check_fixture(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/synthetic-directions.musicxml"
        ),
        include_str!("data/synthetic_score_golden.json"),
    );
}
