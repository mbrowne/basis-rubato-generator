use std::path::Path;

use safetensors::{Dtype, SafeTensors};

use crate::{Error, ModelConfig, Result};

/// The bundled basismixer model, restricted to tempo inference.
///
/// The shared BiGRU and dense layers are kept intact; only the tempo output
/// is exposed. Dynamics prediction is intentionally not part of the API.
pub struct TempoModel {
    config: ModelConfig,
    weights: Weights,
    tempo_output: usize,
}

struct Weights {
    in_mean: Vec<f32>,
    in_std: Vec<f32>,
    out_mean: Vec<f32>,
    out_std: Vec<f32>,
    forward: GruWeights,
    reverse: GruWeights,
    dense_weight: Vec<f32>,
    dense_bias: Vec<f32>,
    output_weight: Vec<f32>,
    output_bias: Vec<f32>,
}

struct GruWeights {
    weight_ih: Vec<f32>,
    weight_hh: Vec<f32>,
    bias_ih: Vec<f32>,
    bias_hh: Vec<f32>,
}

impl TempoModel {
    /// Load a model configuration and its exported safetensors weights.
    pub fn from_files(
        config_path: impl AsRef<Path>,
        weights_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let config = ModelConfig::from_path(config_path)?;
        let weights_path = weights_path.as_ref();
        let bytes = std::fs::read(weights_path).map_err(|source| Error::Read {
            path: weights_path.to_path_buf(),
            source,
        })?;
        Self::from_safetensors(config, &bytes)
    }

    /// Build a model from a validated config and safetensors bytes.
    pub fn from_safetensors(config: ModelConfig, bytes: &[u8]) -> Result<Self> {
        let tensors = SafeTensors::deserialize(bytes)
            .map_err(|error| Error::InvalidWeights(error.to_string()))?;
        let args = &config.args;
        let input = args.input_size;
        let hidden = args.recurrent_size;
        let dense = args.hidden_size;
        let output = args.output_size;

        let load = |name: &str, shape: &[usize]| load_tensor(&tensors, name, shape);
        let gru = |prefix: &str| -> Result<GruWeights> {
            Ok(GruWeights {
                weight_ih: load(&format!("rnn.weight_ih_l0{prefix}"), &[3 * hidden, input])?,
                weight_hh: load(&format!("rnn.weight_hh_l0{prefix}"), &[3 * hidden, hidden])?,
                bias_ih: load(&format!("rnn.bias_ih_l0{prefix}"), &[3 * hidden])?,
                bias_hh: load(&format!("rnn.bias_hh_l0{prefix}"), &[3 * hidden])?,
            })
        };

        let weights = Weights {
            in_mean: load("in_mean", &[input])?,
            in_std: load("in_std", &[input])?,
            out_mean: load("out_mean", &[output])?,
            out_std: load("out_std", &[output])?,
            forward: gru("")?,
            reverse: gru("_reverse")?,
            dense_weight: load("dense.weight", &[dense, 2 * hidden])?,
            dense_bias: load("dense.bias", &[dense])?,
            output_weight: load("output.weight", &[output, dense])?,
            output_bias: load("output.bias", &[output])?,
        };
        let tempo_output = config.tempo_output_index()?;

        Ok(Self {
            config,
            weights,
            tempo_output,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Predict `beat_period_standardized` for each onset.
    ///
    /// `onset_basis` is one 38-wide basis row per unique score onset, in
    /// chronological order. The returned vector has one tempo value per row.
    pub fn predict_tempo(&self, onset_basis: &[Vec<f32>]) -> Result<Vec<f32>> {
        let input_size = self.config.args.input_size;
        for (onset, row) in onset_basis.iter().enumerate() {
            if row.len() != input_size {
                return Err(Error::InvalidInput(format!(
                    "onset {onset} has {} features, expected {input_size}",
                    row.len()
                )));
            }
        }
        if onset_basis.is_empty() {
            return Ok(Vec::new());
        }

        let standardized: Vec<Vec<f32>> = onset_basis
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&self.weights.in_mean)
                    .zip(&self.weights.in_std)
                    .map(|((value, mean), std)| (value - mean) / std)
                    .collect()
            })
            .collect();

        let outputs = self.forward(&standardized);
        Ok(outputs
            .into_iter()
            .map(|output| output[self.tempo_output])
            .collect())
    }

    fn forward(&self, inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let args = &self.config.args;
        let forward_states = self.gru_direction(inputs, &self.weights.forward, false);
        let reverse_states = self.gru_direction(inputs, &self.weights.reverse, true);

        let mut outputs = Vec::with_capacity(inputs.len());
        for (forward, reverse) in forward_states.iter().zip(&reverse_states) {
            let mut concatenated = Vec::with_capacity(2 * args.recurrent_size);
            concatenated.extend_from_slice(forward);
            concatenated.extend_from_slice(reverse);

            let dense = linear(
                &concatenated,
                &self.weights.dense_weight,
                &self.weights.dense_bias,
                args.hidden_size,
                2 * args.recurrent_size,
            );
            let activated: Vec<f32> = dense
                .into_iter()
                .map(|value| if value > 0.0 { value } else { 0.0 })
                .collect();
            let mut output = linear(
                &activated,
                &self.weights.output_weight,
                &self.weights.output_bias,
                args.output_size,
                args.hidden_size,
            );
            for ((value, mean), std) in output
                .iter_mut()
                .zip(&self.weights.out_mean)
                .zip(&self.weights.out_std)
            {
                *value = *value * std + mean;
            }
            outputs.push(output);
        }
        outputs
    }

    fn gru_direction(
        &self,
        inputs: &[Vec<f32>],
        weights: &GruWeights,
        reverse: bool,
    ) -> Vec<Vec<f32>> {
        let hidden_size = self.config.args.recurrent_size;
        let input_size = self.config.args.input_size;
        let sequence_len = inputs.len();
        let mut states = vec![vec![0.0; hidden_size]; sequence_len];
        let mut hidden = vec![0.0; hidden_size];

        for step in 0..sequence_len {
            let index = if reverse {
                sequence_len - 1 - step
            } else {
                step
            };
            let x_projection = linear(
                &inputs[index],
                &weights.weight_ih,
                &weights.bias_ih,
                3 * hidden_size,
                input_size,
            );
            let h_projection = linear(
                &hidden,
                &weights.weight_hh,
                &weights.bias_hh,
                3 * hidden_size,
                hidden_size,
            );

            // PyTorch GRU gate order is reset, update, new.
            for unit in 0..hidden_size {
                let reset = sigmoid(x_projection[unit] + h_projection[unit]);
                let update =
                    sigmoid(x_projection[hidden_size + unit] + h_projection[hidden_size + unit]);
                let new = (x_projection[2 * hidden_size + unit]
                    + reset * h_projection[2 * hidden_size + unit])
                    .tanh();
                hidden[unit] = (1.0 - update) * new + update * hidden[unit];
            }
            states[index].copy_from_slice(&hidden);
        }
        states
    }
}

fn load_tensor(
    tensors: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let tensor = tensors
        .tensor(name)
        .map_err(|error| Error::InvalidWeights(format!("missing tensor {name:?}: {error}")))?;
    if tensor.dtype() != Dtype::F32 {
        return Err(Error::InvalidWeights(format!(
            "tensor {name:?} has dtype {:?}, expected F32",
            tensor.dtype()
        )));
    }
    if tensor.shape() != expected_shape {
        return Err(Error::InvalidWeights(format!(
            "tensor {name:?} has shape {:?}, expected {expected_shape:?}",
            tensor.shape()
        )));
    }
    Ok(tensor
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect())
}

/// Row-major affine transform: `weight` is `[out_size, in_size]`.
fn linear(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    out_size: usize,
    in_size: usize,
) -> Vec<f32> {
    debug_assert_eq!(input.len(), in_size);
    debug_assert_eq!(weight.len(), out_size * in_size);
    debug_assert_eq!(bias.len(), out_size);

    let mut output = vec![0.0; out_size];
    for (row_index, row) in weight.chunks_exact(in_size).enumerate() {
        output[row_index] = bias[row_index]
            + row
                .iter()
                .zip(input)
                .map(|(weight, value)| weight * value)
                .sum::<f32>();
    }
    output
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}
