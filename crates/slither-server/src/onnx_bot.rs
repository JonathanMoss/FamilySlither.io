//! Native ONNX Runtime (`ort`) inference for neural-network bots inside `slither-server`.
//!
//! Expects a model accepting a `[1, OBS_DIM]` (`[1, 80]`) `f32` tensor and outputting
//! at least 2 `f32` values `[steer_norm, boost_logit]` where:
//! - `steer_norm` in `[-1.0, 1.0]` is mapped to a relative heading offset (`±1.2` rad).
//! - `boost_logit` is passed through sigmoid (`> 0.5` activates boost).

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use slither_core::{normalize_angle, InputAction, ObservationTensor, Snake, OBS_DIM};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn shared_ort_env() -> Result<&'static Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .build()
                .map_err(|e| format!("ort environment init failed: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Result of a single ONNX forward pass.
#[derive(Debug, Clone, Copy)]
pub struct NeuralDecision {
    pub action: InputAction,
    /// Debug summary `[steer_norm, boost_prob, confidence]` for `?debug=1`.
    pub debug_outputs: [f32; 3],
}

/// Wrapper around an ONNX Runtime `Session` for zero-Python production bot inference.
pub struct OnnxBotRunner {
    session: Session,
}

impl OnnxBotRunner {
    /// Loads a trained `.onnx` policy model from disk using the shared process-global ORT environment.
    pub fn load(path: &Path) -> Result<Self, String> {
        let env = shared_ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| format!("ort session builder failed: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| format!("ort intra_threads failed: {e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("failed to load ONNX model '{}': {e}", path.display()))?;
        Ok(Self { session })
    }

    /// Runs inference on `obs` and returns an `InputAction` + debug probabilities.
    pub fn infer(&mut self, snake: &Snake, obs: &ObservationTensor) -> Result<NeuralDecision, String> {
        let input = Tensor::from_array(([1usize, OBS_DIM], obs.as_slice().to_vec()))
            .map_err(|e| format!("failed to build input tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| format!("ort inference failed: {e}"))?;

        let (_shape, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract f32 output tensor: {e}"))?;

        let steer_raw = values.first().copied().unwrap_or(0.0);
        let boost_logit = values.get(1).copied().unwrap_or(-2.0);
        let extra_conf = values.get(2).copied().unwrap_or(1.0);

        let steer_norm = steer_raw.clamp(-1.0, 1.0);
        let boost_prob = 1.0 / (1.0 + (-boost_logit.clamp(-12.0, 12.0)).exp());
        // Map [-1, 1] proportionally to +-0.18 rad/tick (matching max_turn_rate * dt ≈ 0.15 rad)
        // so the full action range provides smooth steering instead of saturating into tight circles.
        let target_angle = normalize_angle(snake.heading + steer_norm * 0.18);
        let boost = boost_prob > 0.5;

        Ok(NeuralDecision {
            action: InputAction::new(target_angle, boost),
            debug_outputs: [steer_norm, boost_prob, extra_conf],
        })
    }
}
