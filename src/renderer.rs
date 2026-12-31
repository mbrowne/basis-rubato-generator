//! End-to-end tempo-only score rendering.

use std::path::Path;

use crate::features::compute_basis;
use crate::model::TempoModel;
use crate::score::Score;
use crate::tempo::{aggregate_onsetwise, decode_tempo, group_onsets, TempoPerformance};
use crate::Result;

/// Loads the bundled model and renders a MusicXML score to tempo-only note
/// timing.
pub struct TempoRenderer {
    model: TempoModel,
}

impl TempoRenderer {
    pub fn from_files(config: impl AsRef<Path>, weights: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            model: TempoModel::from_files(config, weights)?,
        })
    }

    /// Predict note timing for an already parsed score.
    pub fn predict_score(&self, score: &Score) -> Result<TempoPerformance> {
        let basis = compute_basis(score, &self.model.config().args.input_names);
        let onsets: Vec<f64> = score.notes.iter().map(|note| note.onset_beats).collect();
        let durations: Vec<f64> = score.notes.iter().map(|note| note.duration_beats).collect();
        let groups = group_onsets(&onsets);
        let onset_basis = aggregate_onsetwise(&basis, &groups)?;
        let predictions = self.model.predict_tempo(&onset_basis)?;
        decode_tempo(&onsets, &durations, &predictions)
    }

    /// Parse a MusicXML file and predict its tempo-only performance.
    pub fn predict_musicxml(&self, path: impl AsRef<Path>) -> Result<(Score, TempoPerformance)> {
        let score = Score::load_musicxml(path)?;
        let performance = self.predict_score(&score)?;
        Ok((score, performance))
    }
}
