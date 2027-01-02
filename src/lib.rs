//! Tempo-only inference and MIDI rendering for the bundled basismixer model.
//!
//! The crate intentionally excludes dynamics rendering: it consumes score
//! features and predicts `beat_period_standardized`, which downstream modules
//! turn into a tempo curve and note timings.
//!
//! # Tempo-map MIDI policy
//!
//! Score tempo markings (numeric metronome marks and words such as
//! Andante/Allegro) define **section boundaries**, but each section's emitted
//! tempo is the model's realized average tempo over that section. This is
//! option A from the completion plan: the model's audible timing is preserved
//! exactly, no word-to-BPM table is needed, and tempo is not applied twice.
//!
//! Within a section, notes are re-expressed relative to that section's
//! constant tempo rather than left on a seconds-derived tick grid. Baked-timing
//! MIDI remains available via [`MidiTempoMode::BakedTiming`] for compatibility
//! and testing.
//!
//! For in-process pipelines that need to process rendered events before the
//! final MIDI is assembled, [`RenderSession`] provides a whole-score session
//! with an optional measure-sized processing path. Both paths perform one
//! full-score inference and one final serialization.
//!
//! # Example
//!
//! ```no_run
//! use rubato_generator::{write_midi, MidiOptions, TempoRenderer};
//!
//! # fn main() -> rubato_generator::Result<()> {
//! let renderer = TempoRenderer::from_files(
//!     "assets/model_config.json",
//!     "assets/model.safetensors",
//! )?;
//! let (score, performance) = renderer.predict_musicxml("score.musicxml")?;
//! write_midi(&score, &performance, MidiOptions::default(), "out.mid")?;
//! # Ok(())
//! # }
//! ```

pub mod config;
pub mod error;
pub mod features;
pub mod midi;
pub mod model;
pub mod pipeline;
pub mod renderer;
pub mod score;
pub mod tempo;
pub mod tempo_map;

pub use config::{ModelArgs, ModelConfig, TEMPO_OUTPUT};
pub use error::{Error, Result};
pub use features::compute_basis;
pub use midi::{
    write_midi, write_midi_bytes, EventKind, EventOrigin, MetaEvent, MidiOptions, MidiTempoMode,
    NoteId, RenderTrack, TrackEvent, TrackId,
};
pub use model::TempoModel;
pub use pipeline::{
    conductor_tempo_events, conductor_time_signatures, ControllerValue, MeasureInfo,
    MeasureTrackView, MeasureView, NoteInfo, RenderSession,
};
pub use renderer::TempoRenderer;
pub use score::{Note, PartInfo, Score, TimeSignature};
pub use tempo::{
    aggregate_onsetwise, decode_tempo, group_onsets, rescale_beat_period, tempo_curve, NoteTiming,
    OnsetGroup, TempoCurve, TempoPerformance, DEFAULT_BEAT_PERIOD_MEAN, DEFAULT_BEAT_PERIOD_STD,
};
pub use tempo_map::{TempoMap, TempoSection};
