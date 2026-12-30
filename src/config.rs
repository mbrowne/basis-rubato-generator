use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

/// Name of the model output that carries tempo information.
pub const TEMPO_OUTPUT: &str = "beat_period_standardized";

/// Top-level basismixer model configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    /// Python `(module, class)` pair. Only `RecurrentModel` is supported.
    pub constructor: (String, String),
    pub args: ModelArgs,
}

/// Architecture and tensor-layout arguments for the bundled model.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub recurrent_size: usize,
    pub n_layers: usize,
    pub hidden_size: usize,
    /// Input basis names in the exact order expected by the model.
    pub input_names: Vec<String>,
    pub input_size: usize,
    pub output_names: Vec<String>,
    pub output_size: usize,
    /// `"onsetwise"` for the bundled model.
    pub input_type: String,
}

impl ModelConfig {
    /// Load and validate a configuration from a JSON file.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| Error::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let config: Self = serde_json::from_str(&text).map_err(|source| Error::Json {
            path: path.to_path_buf(),
            source,
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Check that the architecture is one this crate can execute.
    pub fn validate(&self) -> Result<()> {
        let args = &self.args;
        if self.constructor.1 != "RecurrentModel" {
            return Err(Error::InvalidConfig(format!(
                "unsupported model class {:?}; only RecurrentModel is supported",
                self.constructor.1
            )));
        }
        if args.input_size != args.input_names.len() {
            return Err(Error::InvalidConfig(format!(
                "input_size {} does not match {} input names",
                args.input_size,
                args.input_names.len()
            )));
        }
        if args.output_size != args.output_names.len() {
            return Err(Error::InvalidConfig(format!(
                "output_size {} does not match {} output names",
                args.output_size,
                args.output_names.len()
            )));
        }
        if args.input_type != "onsetwise" {
            return Err(Error::InvalidConfig(format!(
                "unsupported input_type {:?}; only onsetwise is supported",
                args.input_type
            )));
        }
        if args.n_layers != 1 {
            return Err(Error::InvalidConfig(format!(
                "unsupported n_layers {}; only 1 is supported",
                args.n_layers
            )));
        }
        self.tempo_output_index()?;
        Ok(())
    }

    /// Index of `beat_period_standardized` in the model's output vector.
    pub fn tempo_output_index(&self) -> Result<usize> {
        self.args
            .output_names
            .iter()
            .position(|name| name == TEMPO_OUTPUT)
            .ok_or_else(|| {
                Error::InvalidConfig(format!(
                    "model does not produce the {TEMPO_OUTPUT:?} output"
                ))
            })
    }

    /// Position of an input basis name in the model's input vector.
    pub fn input_index(&self, name: &str) -> Option<usize> {
        self.args.input_names.iter().position(|n| n == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = include_str!("../assets/model_config.json");

    fn bundled_config() -> ModelConfig {
        let config: ModelConfig = serde_json::from_str(CONFIG).unwrap();
        config.validate().unwrap();
        config
    }

    #[test]
    fn bundled_config_has_expected_shape() {
        let config = bundled_config();
        assert_eq!(config.args.input_size, 38);
        assert_eq!(config.args.input_names.len(), 38);
        assert_eq!(config.args.recurrent_size, 128);
        assert_eq!(config.args.hidden_size, 64);
        assert_eq!(config.args.output_size, 2);
        assert_eq!(config.tempo_output_index().unwrap(), 1);
    }

    #[test]
    fn input_names_are_in_config_order() {
        let config = bundled_config();
        assert_eq!(config.input_index("polynomial_pitch_basis.pitch"), Some(0));
        assert_eq!(config.input_index("loudness_direction_basis.mf"), Some(3));
        assert_eq!(
            config.input_index("metrical_basis.metrical_2_4_1"),
            Some(37)
        );
    }

    #[test]
    fn rejects_missing_tempo_output() {
        let mut config = bundled_config();
        config.args.output_names = vec!["velocity_trend".to_string()];
        config.args.output_size = 1;
        assert!(matches!(
            config.validate(),
            Err(Error::InvalidConfig(message)) if message.contains(TEMPO_OUTPUT)
        ));
    }
}
