use std::path::PathBuf;

/// Errors produced by the tempo renderer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse JSON from {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    #[error("invalid model weights: {0}")]
    InvalidWeights(String),

    #[error("invalid model input: {0}")]
    InvalidInput(String),

    #[error("failed to parse score: {0}")]
    ScoreParse(String),

    #[error("failed to write MIDI: {0}")]
    Midi(String),
}

/// Convenient result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
