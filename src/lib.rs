//! Tempo-only inference for the bundled basismixer model.
//!
//! The crate intentionally excludes dynamics rendering: it consumes score
//! features and predicts `beat_period_standardized`, which downstream modules
//! turn into a tempo curve and note timings.

pub mod config;
pub mod error;
pub mod features;
pub mod model;
pub mod score;
pub mod tempo;

pub use config::{ModelArgs, ModelConfig, TEMPO_OUTPUT};
pub use error::{Error, Result};
pub use features::compute_basis;
pub use model::TempoModel;
pub use score::{Note, Score, TimeSignature};
pub use tempo::{
    aggregate_onsetwise, decode_tempo, group_onsets, rescale_beat_period, tempo_curve, NoteTiming,
    OnsetGroup, TempoCurve, TempoPerformance, DEFAULT_BEAT_PERIOD_MEAN, DEFAULT_BEAT_PERIOD_STD,
};
