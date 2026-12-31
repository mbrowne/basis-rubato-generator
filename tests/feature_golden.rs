use rubato_generator::{aggregate_onsetwise, compute_basis, group_onsets, Score};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Golden {
    score_notes: Vec<GoldenNote>,
    input_names: Vec<String>,
    basis: Vec<Vec<f32>>,
    basis_note_ids: Vec<String>,
    onset_basis: Vec<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct GoldenNote {
    id: String,
}

fn check_fixture(fixture: &str, golden_json: &str) {
    let score = Score::load_musicxml(fixture).unwrap();
    let golden: Golden = serde_json::from_str(golden_json).unwrap();
    assert_eq!(golden.input_names.len(), 38);
    assert!(golden.basis.iter().all(|row| row.len() == 38));

    let basis = compute_basis(&score, &golden.input_names);
    assert_eq!(basis.len(), golden.basis.len());
    assert_eq!(golden.basis_note_ids.len(), golden.basis.len());
    assert_eq!(golden.score_notes.len(), golden.basis.len());

    // partitura's note_array sorts rows by onset and pitch, while the Rust
    // score keeps chronological/part order. Map oracle rows back by note ID.
    let mut oracle_row_for_note = vec![usize::MAX; basis.len()];
    for (row, id) in golden.basis_note_ids.iter().enumerate() {
        let note_index = golden
            .score_notes
            .iter()
            .position(|note| note.id == *id)
            .unwrap();
        oracle_row_for_note[note_index] = row;
    }

    let mut max_error = 0.0_f32;
    for (column_index, name) in golden.input_names.iter().enumerate() {
        // articulation_feature and metrical_feature index their output by
        // `part.notes_tied`, while most other feature functions use the
        // onset/pitch-sorted note_array. The Rust matrix is in score order.
        let notes_order =
            name.starts_with("articulation_basis.") || name.starts_with("metrical_basis.");
        for note_index in 0..basis.len() {
            let oracle_row = if notes_order {
                note_index
            } else {
                oracle_row_for_note[note_index]
            };
            let actual = basis[note_index][column_index];
            let expected = golden.basis[oracle_row][column_index];
            let error = (actual - expected).abs();
            max_error = max_error.max(error);
            assert!(
                error < 1e-5,
                "note {note_index} column {column_index} ({name}): Rust {actual} vs Python {expected} (error {error})"
            );
        }
    }

    let onsets: Vec<f64> = score.notes.iter().map(|note| note.onset_beats).collect();
    let groups = group_onsets(&onsets);
    let onset_basis = aggregate_onsetwise(&basis, &groups).unwrap();
    assert_eq!(onset_basis.len(), golden.onset_basis.len());
    for (onset_index, (actual, expected)) in onset_basis.iter().zip(&golden.onset_basis).enumerate()
    {
        for (column_index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let error = (actual - expected).abs();
            assert!(
                error < 1e-5,
                "onset {onset_index} column {column_index} ({}): Rust {actual} vs Python {expected} (error {error})",
                golden.input_names[column_index]
            );
        }
    }
    eprintln!("max notewise basis error: {max_error:e}");
}

#[test]
fn matches_python_basis_for_string_quartet() {
    check_fixture(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/string-quartet.musicxml"
        ),
        include_str!("data/score_golden.json"),
    );
}

#[test]
fn matches_python_basis_for_synthetic_directions() {
    check_fixture(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/synthetic-directions.musicxml"
        ),
        include_str!("data/synthetic_score_golden.json"),
    );
}

#[test]
fn zero_fills_unsupported_columns_in_config_order() {
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let names = vec![
        "not_a_real_basis.value".to_string(),
        "polynomial_pitch_basis.pitch^2".to_string(),
        "polynomial_pitch_basis.pitch".to_string(),
    ];
    let basis = compute_basis(&score, &names);
    assert!(basis
        .iter()
        .all(|row| row[0] == 0.0 && row[1] == 0.0 && row[2] > 0.0));
}
