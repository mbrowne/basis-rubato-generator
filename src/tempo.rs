//! Tempo-only decoding: onset grouping, beat-period rescaling, note timing.
//!
//! This is the tempo-only reduction of basismixer's `TimeCodec.decode` for the
//! bundled onsetwise model with neutral `timing` and `articulation_log`.

use crate::{Error, Result};

/// Default render-level mean beat period in seconds (108 BPM).
pub const DEFAULT_BEAT_PERIOD_MEAN: f64 = 60.0 / 108.0;
/// Default render-level beat-period standard deviation in seconds.
pub const DEFAULT_BEAT_PERIOD_STD: f64 = 0.1;
/// `post_process_predictions` clips standardized beat period to this range.
pub const BEAT_PERIOD_STANDARDIZED_LIMIT: f32 = 3.0;
/// Epsilon used by basismixer's stable onset grouping.
pub const ONSET_EPS: f64 = 1e-6;

/// One unique score onset and the indices of the notes that share it.
#[derive(Debug, Clone, PartialEq)]
pub struct OnsetGroup {
    /// Indices into the original note arrays, in stable sorted order.
    pub indices: Vec<usize>,
    /// Mean onset of the notes in this group, in beats.
    pub onset: f64,
}

/// Tempo at each unique score onset.
#[derive(Debug, Clone, PartialEq)]
pub struct TempoCurve {
    /// Unique onset positions in beats, sorted chronologically.
    pub onsets: Vec<f64>,
    /// Seconds per beat at each onset.
    pub beat_periods: Vec<f64>,
}

/// Timing for one note, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoteTiming {
    pub onset: f64,
    pub duration: f64,
}

/// A tempo curve plus per-note timing in the caller's original note order.
#[derive(Debug, Clone, PartialEq)]
pub struct TempoPerformance {
    pub tempo: TempoCurve,
    pub notes: Vec<NoteTiming>,
}

impl TempoPerformance {
    /// Elapsed model seconds at a score beat position.
    ///
    /// The tempo curve is integrated with the same IOI model as
    /// [`decode_tempo`]: each interval uses the beat period of its left onset,
    /// and the first/last period is extended beyond the ends of the curve.
    pub fn seconds_at_beat(&self, beat: f64) -> f64 {
        let onsets = &self.tempo.onsets;
        let periods = &self.tempo.beat_periods;
        if onsets.is_empty() {
            return 0.0;
        }
        if beat <= onsets[0] {
            return (beat - onsets[0]) * periods[0];
        }

        let mut elapsed = 0.0;
        for index in 0..onsets.len().saturating_sub(1) {
            if beat < onsets[index + 1] {
                return elapsed + (beat - onsets[index]) * periods[index];
            }
            elapsed += (onsets[index + 1] - onsets[index]) * periods[index];
        }
        let last = onsets.len() - 1;
        elapsed + (beat - onsets[last]) * periods[last]
    }
}

/// Stable onset grouping, matching `get_unique_onset_idxs`.
///
/// Onsets are stably sorted, then split whenever the gap between consecutive
/// sorted onsets exceeds `eps`. The returned groups are chronological and the
/// indices within each group preserve the original order.
pub fn group_onsets(onsets: &[f64]) -> Vec<OnsetGroup> {
    group_onsets_with_eps(onsets, ONSET_EPS)
}

/// Variant of [`group_onsets`] with an explicit epsilon.
pub fn group_onsets_with_eps(onsets: &[f64], eps: f64) -> Vec<OnsetGroup> {
    let mut order: Vec<usize> = (0..onsets.len()).collect();
    order.sort_by(|&left, &right| {
        onsets[left]
            .partial_cmp(&onsets[right])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut groups: Vec<OnsetGroup> = Vec::new();
    let mut previous_onset = None;
    for index in order {
        let onset = onsets[index];
        let starts_group = match previous_onset {
            None => true,
            Some(previous) => onset - previous > eps,
        };
        if starts_group {
            groups.push(OnsetGroup {
                indices: vec![index],
                onset: 0.0,
            });
        } else if let Some(group) = groups.last_mut() {
            group.indices.push(index);
        }
        previous_onset = Some(onset);
    }

    for group in &mut groups {
        group.onset = group
            .indices
            .iter()
            .map(|&index| onsets[index])
            .sum::<f64>()
            / group.indices.len() as f64;
    }
    groups
}

/// Aggregate notewise basis rows into onsetwise means.
pub fn aggregate_onsetwise(notewise: &[Vec<f32>], groups: &[OnsetGroup]) -> Result<Vec<Vec<f32>>> {
    let width = notewise.first().map_or(0, Vec::len);
    if let Some((row_index, row)) = notewise
        .iter()
        .enumerate()
        .find(|(_, row)| row.len() != width)
    {
        return Err(Error::InvalidInput(format!(
            "note {row_index} has {} features, expected {width}",
            row.len()
        )));
    }

    let mut onsetwise = Vec::with_capacity(groups.len());
    for group in groups {
        let mut mean = vec![0.0; width];
        for &index in &group.indices {
            let row = notewise.get(index).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "onset group references note {index}, but there are only {} notes",
                    notewise.len()
                ))
            })?;
            for (sum, value) in mean.iter_mut().zip(row) {
                *sum += value;
            }
        }
        let count = group.indices.len() as f32;
        for value in &mut mean {
            *value /= count;
        }
        onsetwise.push(mean);
    }
    Ok(onsetwise)
}

/// Rescale a clipped standardized beat period to seconds per beat.
///
/// basismixer stores the rescaled beat period in a `float32` structured array,
/// so the render-level mean/std are applied in `f32` for parity.
pub fn rescale_beat_period(standardized: f32) -> f64 {
    let clipped = standardized.clamp(
        -BEAT_PERIOD_STANDARDIZED_LIMIT,
        BEAT_PERIOD_STANDARDIZED_LIMIT,
    );
    let mean = DEFAULT_BEAT_PERIOD_MEAN as f32;
    let std = DEFAULT_BEAT_PERIOD_STD as f32;
    (clipped * std + mean) as f64
}

/// Build a tempo curve from one standardized prediction per unique onset.
pub fn tempo_curve(
    score_onsets: &[f64],
    score_durations: &[f64],
    onset_predictions: &[f32],
) -> Result<TempoCurve> {
    validate_lengths(score_onsets, score_durations, onset_predictions)?;
    let groups = group_onsets(score_onsets);
    if onset_predictions.len() != groups.len() {
        return Err(Error::InvalidInput(format!(
            "got {} onset predictions for {} unique onsets",
            onset_predictions.len(),
            groups.len()
        )));
    }
    Ok(TempoCurve {
        onsets: groups.iter().map(|group| group.onset).collect(),
        beat_periods: onset_predictions
            .iter()
            .map(|&prediction| rescale_beat_period(prediction))
            .collect(),
    })
}

/// Decode score onsets/durations and onsetwise tempo predictions to seconds.
///
/// Note order is preserved from the caller's arrays, unlike the Python
/// `PerformanceCodec`, which sorts by pitch/onset and then zips IDs in a
/// different order. Timing values themselves match the Python decode.
pub fn decode_tempo(
    score_onsets: &[f64],
    score_durations: &[f64],
    onset_predictions: &[f32],
) -> Result<TempoPerformance> {
    let tempo = tempo_curve(score_onsets, score_durations, onset_predictions)?;
    if score_onsets.is_empty() {
        return Ok(TempoPerformance {
            tempo,
            notes: Vec::new(),
        });
    }

    let groups = group_onsets(score_onsets);
    let last_onset = score_onsets
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let last_offset = score_onsets
        .iter()
        .zip(score_durations)
        .map(|(onset, duration)| onset + duration)
        .fold(f64::NEG_INFINITY, f64::max);
    let last_time = (last_onset + f32::EPSILON as f64).max(last_offset);

    // `u_onset` has one extra terminal entry, giving one IOI per unique onset.
    let mut unique_onsets: Vec<f64> = groups.iter().map(|group| group.onset).collect();
    unique_onsets.push(last_time);
    let mut cumulative_onset = 0.0;
    let mut group_onsets_seconds = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        group_onsets_seconds.push(cumulative_onset);
        cumulative_onset +=
            (unique_onsets[index + 1] - unique_onsets[index]) * tempo.beat_periods[index];
        debug_assert!(!group.indices.is_empty());
    }

    let mut notes = vec![
        NoteTiming {
            onset: 0.0,
            duration: 0.0,
        };
        score_onsets.len()
    ];
    for (group_index, group) in groups.iter().enumerate() {
        // NumPy 1.x computes `eq_onset - timing` with the f64 scalar
        // `eq_onset[i]` and the f32 timing array; value-based casting makes the
        // result f32, so the stored onset is rounded to f32 before the f64
        // min-subtraction. Mirror that rounding for parity.
        let onset = group_onsets_seconds[group_index] as f32 as f64;
        for &note_index in &group.indices {
            notes[note_index] = NoteTiming {
                onset,
                duration: score_durations[note_index] * tempo.beat_periods[group_index],
            };
        }
    }

    let first_onset = notes
        .iter()
        .map(|note| note.onset)
        .fold(f64::INFINITY, f64::min);
    for note in &mut notes {
        note.onset -= first_onset;
    }

    Ok(TempoPerformance { tempo, notes })
}

fn validate_lengths(
    score_onsets: &[f64],
    score_durations: &[f64],
    onset_predictions: &[f32],
) -> Result<()> {
    if score_onsets.len() != score_durations.len() {
        return Err(Error::InvalidInput(format!(
            "got {} onsets but {} durations",
            score_onsets.len(),
            score_durations.len()
        )));
    }
    if score_onsets.is_empty() && !onset_predictions.is_empty() {
        return Err(Error::InvalidInput(format!(
            "got {} predictions for an empty score",
            onset_predictions.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_stable_and_sorted() {
        let onsets = [2.0, 0.0, 2.0 + 5e-7, 1.0, 0.0];
        let groups = group_onsets(&onsets);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].indices, vec![1, 4]);
        assert_eq!(groups[0].onset, 0.0);
        assert_eq!(groups[1].indices, vec![3]);
        assert_eq!(groups[2].indices, vec![0, 2]);
        assert!((groups[2].onset - (2.0 + 2.5e-7)).abs() < 1e-12);
    }

    #[test]
    fn epsilon_splits_close_onsets() {
        let onsets = [0.0, 1.0, 1.0 + 2e-6];
        assert_eq!(group_onsets_with_eps(&onsets, 1e-6).len(), 3);
        assert_eq!(group_onsets_with_eps(&onsets, 1e-5).len(), 2);
    }

    #[test]
    fn aggregates_basis_per_onset() {
        let notewise = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let groups = group_onsets(&[0.0, 0.0, 1.0]);
        let onsetwise = aggregate_onsetwise(&notewise, &groups).unwrap();
        assert_eq!(onsetwise, vec![vec![2.0, 3.0], vec![5.0, 6.0]]);
    }

    #[test]
    fn rescales_and_clips_standardized_tempo() {
        assert!((rescale_beat_period(0.0) - 60.0 / 108.0).abs() < 1e-7);
        assert!((rescale_beat_period(100.0) - 0.855_555_555_555_555_6).abs() < 1e-7);
        assert!((rescale_beat_period(-100.0) - 0.255_555_555_555_555_54).abs() < 1e-7);
    }

    #[test]
    fn rejects_mismatched_predictions() {
        let error = decode_tempo(&[0.0, 1.0], &[1.0, 1.0], &[0.0]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(message) if message.contains("1")));
    }
}
