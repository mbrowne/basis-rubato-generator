//! Config-driven score basis extraction.
//!
//! The bundled model consumes a fixed list of named basis columns. This module
//! reproduces the subset of partitura's note features used by that list, in
//! the exact order requested by the model configuration. Unsupported columns
//! are present and zero-filled so the output always has the configured width.

use std::collections::HashMap;

use crate::score::{
    LoudnessDirection, LoudnessDirectionKind, Score, TempoDirection, TempoDirectionKind,
};

const EPS: f64 = 1e-6;

const TEMPO_CONSTANTS: &[&str] = &[
    "adagio",
    "largo",
    "lento",
    "grave",
    "larghetto",
    "adagietto",
    "andante",
    "andantino",
    "moderato",
    "allegretto",
    "allegro",
    "vivace",
    "presto",
    "prestissimo",
    "unknown_constant",
];

const LOUDNESS_CONSTANTS: &[&str] = &[
    "ppp",
    "pp",
    "p",
    "mp",
    "mf",
    "f",
    "ff",
    "fff",
    "unknown_constant",
];

const LOUDNESS_IMPULSIVES: &[&str] = &["fp", "sf", "sfp", "sfz", "unknown_impulsive"];

/// Compute the configured basis matrix, one row per tie-resolved note.
pub fn compute_basis(score: &Score, input_names: &[String]) -> Vec<Vec<f32>> {
    let mut cache: HashMap<&str, Vec<f32>> = HashMap::new();
    let mut columns = Vec::with_capacity(input_names.len());

    for name in input_names {
        let column = cache
            .entry(name.as_str())
            .or_insert_with(|| compute_column(score, name))
            .clone();
        columns.push(column);
    }

    (0..score.notes.len())
        .map(|note_index| {
            columns
                .iter()
                .map(|column| column[note_index])
                .collect::<Vec<f32>>()
        })
        .collect()
}

fn compute_column(score: &Score, name: &str) -> Vec<f32> {
    let note_count = score.notes.len();
    if let Some(feature) = name.strip_prefix("polynomial_pitch_basis.") {
        if feature == "pitch" {
            return score
                .notes
                .iter()
                .map(|note| note.pitch as f32 / 127.0)
                .collect();
        }
        return vec![0.0; note_count];
    }
    if let Some(feature) = name.strip_prefix("duration_basis.") {
        if feature == "duration" {
            return score
                .notes
                .iter()
                .map(|note| note.duration_beats as f32)
                .collect();
        }
        return vec![0.0; note_count];
    }
    if let Some(feature) = name.strip_prefix("loudness_direction_basis.") {
        return loudness_direction_column(score, feature);
    }
    if let Some(feature) = name.strip_prefix("tempo_direction_basis.") {
        return tempo_direction_column(score, feature);
    }
    if let Some(feature) = name.strip_prefix("articulation_basis.") {
        return match feature {
            "accent" => score
                .notes
                .iter()
                .map(|note| f32::from(note.accent))
                .collect(),
            "staccato" => score
                .notes
                .iter()
                .map(|note| f32::from(note.staccato))
                .collect(),
            _ => vec![0.0; note_count],
        };
    }
    if let Some(feature) = name.strip_prefix("slur_basis.") {
        return slur_column(score, feature);
    }
    if let Some(feature) = name.strip_prefix("fermata_basis.") {
        if feature == "fermata" {
            return score
                .notes
                .iter()
                .map(|note| {
                    f32::from(
                        score
                            .fermatas
                            .iter()
                            .any(|fermata| (*fermata - note.start).abs() < 1e-9),
                    )
                })
                .collect();
        }
        return vec![0.0; note_count];
    }
    if name.starts_with("grace_basis.") {
        // Grace notes are omitted by the score parser, matching the normal
        // basismixer render path after `remove_grace_notes`.
        return vec![0.0; note_count];
    }
    if let Some(feature) = name.strip_prefix("metrical_basis.") {
        return metrical_column(score, feature);
    }
    vec![0.0; note_count]
}

fn loudness_direction_column(score: &Score, feature: &str) -> Vec<f32> {
    let mut values = vec![0.0; score.notes.len()];
    for direction in &score.loudness_directions {
        if loudness_feature_name(direction) != feature {
            continue;
        }
        for (value, note) in values.iter_mut().zip(&score.notes) {
            *value += direction_activation_loudness(score, direction, note.start) as f32;
        }
    }
    values
}

fn tempo_direction_column(score: &Score, feature: &str) -> Vec<f32> {
    let mut values = vec![0.0; score.notes.len()];
    for direction in &score.tempo_directions {
        if direction.kind == TempoDirectionKind::Numeric {
            continue;
        }
        if tempo_feature_name(direction) != feature {
            continue;
        }
        for (value, note) in values.iter_mut().zip(&score.notes) {
            *value += direction_activation_tempo(score, direction, note.start) as f32;
        }
    }
    values
}

fn loudness_feature_name(direction: &LoudnessDirection) -> String {
    match direction.kind {
        LoudnessDirectionKind::Constant => {
            if LOUDNESS_CONSTANTS.contains(&direction.text.as_str()) {
                direction.text.clone()
            } else {
                "unknown_constant".to_string()
            }
        }
        LoudnessDirectionKind::Impulsive => {
            if LOUDNESS_IMPULSIVES.contains(&direction.text.as_str()) {
                direction.text.clone()
            } else {
                "unknown_impulsive".to_string()
            }
        }
        LoudnessDirectionKind::Increasing => "loudness_incr".to_string(),
        LoudnessDirectionKind::Decreasing => "loudness_decr".to_string(),
    }
}

fn tempo_feature_name(direction: &TempoDirection) -> String {
    match direction.kind {
        TempoDirectionKind::Constant => {
            if TEMPO_CONSTANTS.contains(&direction.text.as_str()) {
                direction.text.clone()
            } else {
                "unknown_constant".to_string()
            }
        }
        TempoDirectionKind::Reset => {
            let text = direction.reference.as_deref().unwrap_or("");
            if TEMPO_CONSTANTS.contains(&text) {
                text.to_string()
            } else {
                "unknown_constant".to_string()
            }
        }
        TempoDirectionKind::Increasing => "tempo_incr".to_string(),
        TempoDirectionKind::Decreasing => "tempo_decr".to_string(),
        TempoDirectionKind::Numeric => "unknown_constant".to_string(),
    }
}

fn direction_activation_loudness(score: &Score, direction: &LoudnessDirection, onset: f64) -> f64 {
    match direction.kind {
        LoudnessDirectionKind::Constant => constant_activation(
            direction.start,
            direction.end.unwrap_or(direction.start),
            onset,
        ),
        LoudnessDirectionKind::Impulsive => impulsive_activation(direction.start, onset),
        LoudnessDirectionKind::Increasing | LoudnessDirectionKind::Decreasing => {
            dynamic_activation(score, direction.start, direction.end, onset)
        }
    }
}

fn direction_activation_tempo(score: &Score, direction: &TempoDirection, onset: f64) -> f64 {
    match direction.kind {
        TempoDirectionKind::Constant | TempoDirectionKind::Reset => constant_activation(
            direction.start,
            direction.end.unwrap_or(direction.start),
            onset,
        ),
        TempoDirectionKind::Increasing | TempoDirectionKind::Decreasing => {
            dynamic_activation(score, direction.start, direction.end, onset)
        }
        TempoDirectionKind::Numeric => 0.0,
    }
}

/// Activation for a constant direction, matching
/// `[start - eps, start, end - eps, end] -> [0, 1, 1, 0]`.
fn constant_activation(start: f64, end: f64, onset: f64) -> f64 {
    linear_interp(
        &[
            (start - EPS, 0.0),
            (start, 1.0),
            (end - EPS, 1.0),
            (end, 0.0),
        ],
        onset,
    )
}

/// Activation for an impulsive direction, matching
/// `[start - eps, start, start + eps] -> [0, 1, 0]`.
fn impulsive_activation(start: f64, onset: f64) -> f64 {
    linear_interp(
        &[(start - EPS, 0.0), (start, 1.0), (start + EPS, 0.0)],
        onset,
    )
}

/// Activation for a dynamic (wedge/ritardando/crescendo) direction.
///
/// This mirrors partitura's `feature_function_activation`, including its
/// second `if/else` quirk: dynamic tempo directions also look for the next
/// `ConstantLoudnessDirection` when determining the sustained end.
fn dynamic_activation(score: &Score, start: f64, end: Option<f64>, onset: f64) -> f64 {
    let direction_end = end.unwrap_or_else(|| score.measure_start_at(start));
    let next_constant = score
        .loudness_directions
        .iter()
        .filter(|direction| {
            direction.kind == LoudnessDirectionKind::Constant && direction.start > start + 1e-9
        })
        .map(|direction| direction.start)
        .min_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let sustained_end = next_constant.unwrap_or(direction_end + 1.0);
    linear_interp(
        &[
            (start, 0.0),
            (direction_end - EPS, 1.0),
            (sustained_end - EPS, 1.0),
        ],
        onset,
    )
}

fn slur_column(score: &Score, feature: &str) -> Vec<f32> {
    let increasing = match feature {
        "slur_incr" => true,
        "slur_decr" => false,
        _ => return vec![0.0; score.notes.len()],
    };
    let mut values = vec![0.0; score.notes.len()];
    for slur in &score.slurs {
        let Some(end) = slur.end else {
            continue;
        };
        let (y0, y1) = if increasing { (0.0, 1.0) } else { (1.0, 0.0) };
        for (value, note) in values.iter_mut().zip(&score.notes) {
            let sample = linear_interp(&[(slur.start, y0), (end, y1)], note.start);
            if sample.is_nan() {
                // partitura filters NaNs out of the slur basis after summing.
                *value = 0.0;
            } else {
                *value += sample as f32;
            }
        }
    }
    values
}

fn metrical_column(score: &Score, feature: &str) -> Vec<f32> {
    score
        .notes
        .iter()
        .map(|note| {
            let signature = score.time_signature_at(note.start);
            let measure_start = score.measure_start_at(note.start);
            let position =
                score.beat_map.beat_at(note.start) - score.beat_map.beat_at(measure_start);
            let name = if position.rem_euclid(1.0) < 1e-6 {
                format!(
                    "metrical_{}_{}_{}",
                    signature.beats, signature.beat_type, position as i64
                )
            } else {
                format!("metrical_{}_{}_weak", signature.beats, signature.beat_type)
            };
            f32::from(name == feature)
        })
        .collect()
}

/// Piecewise-linear interpolation with the semantics used by
/// `scipy.interpolate.interp1d(x, y, bounds_error=False, fill_value=0)`:
/// points are stably sorted by x, values outside the x range map to zero, and
/// exact interior knots return their associated y value.
fn linear_interp(points: &[(f64, f64)], x: f64) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    let mut sorted = points.to_vec();
    sorted.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if sorted.len() == 1 {
        return if x == sorted[0].0 { sorted[0].1 } else { 0.0 };
    }
    if x < sorted[0].0 || x > sorted[sorted.len() - 1].0 {
        return 0.0;
    }

    // numpy.searchsorted(..., side="left"), clipped to [1, len - 1].
    let mut upper = sorted.partition_point(|(px, _)| *px < x).max(1);
    if upper >= sorted.len() {
        upper = sorted.len() - 1;
    }
    let (x0, y0) = sorted[upper - 1];
    let (x1, y1) = sorted[upper];
    let slope = (y1 - y0) / (x1 - x0);
    slope * (x - x0) + y0
}

#[cfg(test)]
mod tests {
    use super::linear_interp;

    #[test]
    fn interpolation_matches_scipy_conventions() {
        let points = [(1.0, 0.0), (2.0, 1.0), (3.0, 1.0), (4.0, 0.0)];
        assert_eq!(linear_interp(&points, 0.5), 0.0);
        assert_eq!(linear_interp(&points, 1.0), 0.0);
        assert_eq!(linear_interp(&points, 1.5), 0.5);
        assert_eq!(linear_interp(&points, 2.0), 1.0);
        assert_eq!(linear_interp(&points, 3.5), 0.5);
        assert_eq!(linear_interp(&points, 4.0), 0.0);
        assert_eq!(linear_interp(&points, 4.5), 0.0);

        // Dynamic directions can produce unsorted knots; partitura's
        // interp1d sorts them stably before evaluating.
        let unsorted = [(3.0, 0.0), (1.0, 1.0), (5.0, 1.0)];
        assert_eq!(linear_interp(&unsorted, 3.0), 0.0);
        assert_eq!(linear_interp(&unsorted, 4.0), 0.5);
    }
}
