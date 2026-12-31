# Handoff Report

## 1) Executive summary

- The requested port is a **tempo-only Rust library**, not a port of basismixer's dynamics renderer. The clean boundary is: MusicXML score -> the bundled BiGRU's `beat_period_standardized` prediction -> a tempo/timing curve -> optional fixed-velocity MIDI. The existing `velocity_trend`/`velocity_dev`/`velocity` output path and the codec encode/training path can be omitted.
- The main constraint is that the bundled model is shared, not tempo-only: it has 38 inputs (including eight loudness-direction columns) and two outputs (`velocity_trend`, `beat_period_standardized`). The velocity **output** can be discarded without changing tempo, but zeroing/removing loudness **inputs** changes tempo predictions. The plan therefore makes loudness-conditioning an explicit policy: retain the eight columns for Python-parity, or zero them for a strict no-loudness port and accept/retrain for the changed model behavior.
- Confidence level: **High** for the isolation points and execution semantics; **Medium** for real-score feature parity until a representative MusicXML corpus is available.

## 2) Problem statement

- User-reported symptom: not a runtime bug. The user wants to port only tempo adjustments from `/Users/mbrowne/_temp/basismixer` into a reusable Rust crate callable by other Rust applications, excluding dynamics/loudness-variation functionality.
- Expected behavior: a Rust library loads a score and the bundled model, predicts tempo over time, and returns tempo/timing data; MIDI writing may be an optional library feature. No Python runtime, training, audio rendering, or dynamics prediction should be required.
- Scope/environment/platform constraints:
  - Target workspace is `/Users/mbrowne/dev/mockup-naturalizer/rubato-generator-worktrees/anaheim-142` (currently empty apart from `.context`/`.agentastic`/git metadata).
  - Source of truth is the separate checkout `/Users/mbrowne/_temp/basismixer`, not the target workspace.
  - The source checkout has user changes: modified `basismixer/predictive_models/base.py`, `basismixer/utils/music.py`, `bin/render_performance.py`, plus untracked `docs/`, `out/`, and `tmp/`. Do not overwrite them.
  - Working Python oracle environment: `/opt/homebrew/Caskroom/miniconda/base/envs/basismixer/bin/python` with Python 3.9.25, partitura 1.3.0, torch 2.6.0, numpy 1.23.5, scipy 1.13.1. The checkout's `venv/` is Python 3.14 and has none of these packages.
- Reproduction status: **Partially reproduced**. A synthetic 15-note, 4/4 MusicXML score ran through the Python model and codec. A tempo-only algebraic reduction matched the full codec. No real-world score corpus or Rust implementation exists yet.

## 3) Most likely root cause

- Mechanism: the primary porting hazard is **shared model state**, not an unavoidable dependency on the dynamics codec. `RecurrentModel` consumes all 38 basis columns and produces two outputs. `FullPredictiveModel.predict()` maps/aggregates those inputs, while `TimeCodec.decode()` independently consumes only tempo, timing, and articulation fields. Therefore:
  - dropping output index 1's sibling (`velocity_trend`) is safe;
  - dropping eight loudness input columns is not equivalent to the original model;
  - if “no dynamics features” is literal, preserve the 38-wide input tensor and zero indices 3–10, documenting that this is a new inference configuration rather than parity.
- Why it likely causes the symptom: a naive port that omits loudness parsing and shrinks the GRU input will either fail to load the weights or silently feed misaligned columns. A naive port that keeps loudness parsing may violate the user's requested scope. A naive port that removes all “dynamics” code can also accidentally remove required input-direction semantics.
- Evidence:
  - `basismixer/assets/sample_models/.../config.json:10-56` defines 38 inputs and outputs `["velocity_trend", "beat_period_standardized"]`.
  - `basismixer/predictive_models/base.py:102-161` maps model input names and predicts all outputs; `basismixer/predictive_models/architectures.py:139-150` runs the shared BiGRU and dense head.
  - `basismixer/performance_codec.py:609-652` shows time decoding does not read velocity fields.
  - In the synthetic probe, zeroing the eight loudness inputs changed note onsets by up to **0.1953 s** by the 15th note. This is large enough to matter musically.
- Missing evidence / uncertainty: no real-score corpus has been run to quantify the distribution of that change, and no listening/quality evaluation has been done. The best policy if loudness parsing is prohibited is therefore not yet proven.
- Fastest validation step: run the Python oracle on 5–10 representative scores, dump the 38-column basis and tempo outputs, then repeat with columns 3–10 zeroed. Compare tempo curves and rendered onset times before writing the Rust feature layer.

## 4) Other plausible hypotheses

- Hypothesis: `beat_period` is not simply quarter-note BPM, and a tempo-map exporter can silently change timing.
  - Why plausible: `predict()` uses `part.beat_map`, whose unit is the time-signature denominator (`beat_type / 4` quarters). `TimeCodec` interprets `beat_period` in seconds per such beat. MIDI `set_tempo` is microseconds per quarter.
  - Why less likely than the top cause: this is well-defined and straightforward once tested; it is an implementation trap rather than an unresolved architectural dependency.
  - How to validate quickly: generate 4/4, 6/8, and 2/2 fixtures with time-signature changes; compare Rust beat maps and decoded seconds to Python. For a tempo meta-event, use `mpq = beat_period * beat_type / 4 * 1_000_000`.
- Hypothesis: feature-name alignment and zero-filled columns, rather than neural inference, will dominate parity errors.
  - Why plausible: Python constructs a zero matrix in sorted model-input order and fills only names returned by partitura. Current partitura returns only `polynomial_pitch_feature.pitch`, so configured `pitch^2` and `pitch^3` columns remain zero. Grace notes are removed, so grace columns are also zero in the normal render path.
  - Why less likely than the top cause: the zero-fill behavior is explicit in `compute_basis_from_score()` and easy to reproduce once known.
  - How to validate quickly: golden-test the basis matrix per score, not just the final MIDI, and assert which columns are intentionally zero.
- Hypothesis: MIDI output will be expected to contain a real tempo map, whereas Python's current render path bakes timing into notes at a fixed 120 BPM.
  - Why plausible: `save_performance_midi()` defaults to `mpq=500000`; the untracked `out/String Orchestra 15e.mid` contains one tempo event (500000 at tick 0) and no subsequent tempo events.
  - Why less likely than the top cause: it does not affect the predicted tempo curve, only its serialization contract.
  - How to validate quickly: decide whether the library's primary output is `TempoCurve` plus baked-timing MIDI, a tempo-meta-track, or both. Test actual playback, not only event dumps.

## 5) Relevant architecture / execution flow

- Current Python render flow:
  `score file -> load_score() -> _to_part() -> remove_grace_notes() -> make_note_feats() -> zero/fill 38 columns -> stable onset grouping on part.beat_map -> mean basis per onset -> input standardization -> bidirectional GRU -> dense+ReLU -> output de-standardization -> [velocity_trend, beat_period_standardized] -> clip -> tempo rescale -> cumulative onset seconds -> note durations -> fixed-velocity-or-model velocity MIDI`
- Tempo-only library flow:
  `MusicXML/.mxl -> Rust Score IR -> config-driven basis matrix (38 columns, explicit zeros) -> stable onset groups -> TempoModel (BiGRU + dense head) -> beat_period_standardized per onset -> clip [-3,3] -> beat_period = value * 0.1 + 60/108 -> TempoCurve -> optional note timing and MIDI`
- Dynamics branch to remove: `velocity_trend`/`velocity_dev` defaults, dynamics codecs, velocity clipping/sanitization, and velocity output-head rows. Keep a single configurable constant MIDI velocity.
- Model standardization has two distinct stages:
  1. neural input/output standardization using `in_mean`, `in_std`, `out_mean`, `out_std` in the checkpoint;
  2. render-level conversion from standardized beat period to seconds using defaults `beat_period_mean = 60/108` and `beat_period_std = 0.1` in `utils/rendering.py`.
- The bundled model is onsetwise. For this exact model and neutral `timing=0`, `articulation_log=0`, note expansion followed by codec re-averaging can be collapsed to one tempo prediction per unique onset. The synthetic probe matched full decode within `8.35e-7` seconds for onsets and `1.20e-7` seconds for durations.
- Async/lifecycle boundaries: none in the render path. The model should be loaded once and reused; score parsing and inference are synchronous. The only external processes should be optional one-time Python oracle/export scripts during development, never at Rust runtime.

## 6) Relevant files and symbols

- `/Users/mbrowne/_temp/basismixer/bin/render_performance.py` — `load_model`, `compute_basis_from_score`, `predict`; entrypoint, feature-name alignment/zero-fill, score onset extraction. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/predictive_models/base.py` — `standardize`, `FullPredictiveModel.predict`, `PredictiveModel.predict`; input mapping, onset aggregation, model output assembly/defaults. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/predictive_models/architectures.py` — `RecurrentModel.__init__`, `init_hidden`, `forward`; exact BiGRU/dense architecture. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/performance_codec.py` — `TimeCodec.decode`, `decode_articulation`, `beat_period_standardized_rescale`, `get_unique_seq`, `PerformanceCodec.decode`, `get_timing_codec`; tempo-to-seconds and note timing. Encode/monotonize/dynamics sections are out of scope. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/utils/rendering.py` — `DEFAULT_VALUES`, `RENDER_CONFIG`, `get_all_output_names`, `post_process_predictions`; required defaults and clipping. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/utils/music.py` — `_to_part`, `load_score`, `get_unique_onset_idxs`, `notewise_to_onsetwise`, `onsetwise_to_notewise`; score loading, stable grouping, chord aggregation. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/utils/generic.py` — `clip`; only a small helper is needed from this file. **Context**.
- `/Users/mbrowne/_temp/basismixer/basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/config.json` — authoritative model input order, output order, architecture args. **Primary**.
- `/Users/mbrowne/_temp/basismixer/basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/model_params.pth` — 1.7 MB checkpoint with `state_dict`, standardization buffers, and optimizer state. Required for export but excluded from the text bundle. **Primary**.
- `/opt/homebrew/Caskroom/miniconda/base/envs/basismixer/lib/python3.9/site-packages/partitura/musicanalysis/note_features.py` — exact feature semantics for partitura 1.3.0. **Primary external reference**, not in bundle.
- `/opt/homebrew/Caskroom/miniconda/base/envs/basismixer/lib/python3.9/site-packages/partitura/score.py` — `_time_interpolator`, `beat_map`, `notes_tied`, time-signature and timeline semantics. **Primary external reference**, not in bundle.
- `/Users/mbrowne/_temp/basismixer/tmp/rust-migration-analysis.md` — prior broad port analysis, including the `musicxml`/`midly` recommendation. **Context**.
- `/Users/mbrowne/_temp/basismixer/README.md` — usage and asset/code licensing. **Context**.

## 7) Evidence log

- Verified the source tree and current modifications with `git status`; no source files were edited during this investigation.
- Found a usable conda environment after the checkout `venv` failed imports. Used partitura 1.3.0 and torch 2.6.0 directly.
- Inspected checkpoint `state_dict`: `in_mean/in_std` are 38-wide; `out_mean/out_std` are 2-wide; GRU weights are `(384,38)` and `(384,128)` in each direction; dense is `(64,256)`; output is `(2,64)`. `in_std` has a minimum of `1e-5`, so do not replace tiny scales with zero.
- Confirmed checkpoint tempo output normalization is `out_mean[1] = -0.08891249`, `out_std[1] = 0.76942849`; this is separate from render-level mean/std.
- Ran `get_all_output_names(['beat_period_standardized','velocity_trend'])`; it produces `('velocity_trend','velocity_dev','beat_period_standardized','beat_period_mean','beat_period_std','timing','articulation_log')`. `get_performance_codec` successfully selected standardized tempo normalization.
- Built a synthetic 15-note 4/4 MusicXML with `Andante`, `rit.`, dynamics, crescendo and diminuendo. Python produced a `(15,38)` basis and finite tempo/note timings.
- Verified the tempo-only collapse against full `TimeCodec.decode`: max onset error `8.34e-7` s; max duration error `1.19e-7` s.
- Zeroing only the eight loudness basis columns on that fixture changed late note onsets by up to `0.1953` s and the final note duration by `0.0456` s. This falsifies the idea that loudness inputs can be removed for free.
- Verified current partitura leaves configured `pitch^2` and `pitch^3` columns zero on the fixture; only `polynomial_pitch_basis.pitch` is returned.
- Parsed `out/String Orchestra 15e.mid`: format 0, one track, PPQ 480, one `set_tempo` of 500000 at tick 0. This file is only an output artifact; its input score is absent, so it is not a parity fixture.
- Failed leads/ruled out: no need to port `tempo_by_average`, `tempo_by_derivative`, `monotonize_times`, SciPy interpolation, performance encoding, or the dynamics codec for the render-only bundled model.

## 8) Tribal knowledge / gotchas

- `compute_basis_from_score()` sorts/aligns names and **zero-fills missing names**. Missing basis columns are intentional behavior, not an error. Keep the tensor 38-wide even when implementing a subset.
- Model config order is not the sorted order used by `load_model()`. The model expects config order at its input. Building directly in config order is valid; feeding a sorted matrix directly into the GRU is not.
- The normal render path calls `remove_grace_notes(part)`, so a parity port can omit grace-note expansion and leave grace columns zero. Do not “improve” this without changing model behavior.
- The configured metrical columns cover only selected 3/4, 6/8, and 2/4 positions. Other meter descriptors are absent and become zero. This explains why even a 4/4 probe has all configured metrical columns zero.
- `beat_period_mean` and `beat_period_std` are overwritten with their global means in `PerformanceCodec.decode()`. With defaults they are constants; do not treat them as freely varying per-note values.
- `post_process_predictions()` clips `beat_period_standardized` to `[-3,3]`. There is no second BPM clamp after rescaling.
- TimeCodec duration is `score_duration * beat_period_at_note_onset`; it does not integrate tempo changes over a sustained note. Tempo-map MIDI with notes on a score-tick grid can therefore produce different note-off durations from Python.
- The final score-offset interval is constructed in `get_unique_seq()`, but its final cumulative onset is not used for note onsets in the decode loop. Avoid over-focusing on that endpoint when reproducing timing.
- `PerformanceCodec.decode()` sorts pitch/timing arrays but zips them with the original `snote_ids` order. IDs are not reliable after decode; MIDI pitch/time arrays are what matter. Preserve IDs in the new IR rather than copying this bug.
- partitura 1.3.0 `feature_function_activation()` has a suspicious `if/else` chain: for tempo directions, the next constant **loudness** direction can overwrite the next constant tempo direction used to sustain a ramp. Capture golden output before correcting this.
- For a MIDI tempo-map export, `beat_type` conversion matters: `seconds_per_quarter = beat_period * beat_type / 4`. A default-looking 0.5556 s beat in 6/8 is not 108 quarter-note BPM.
- Partitura's `_time_interpolator()` includes an anacrusis correction: a short first measure can shift beat coordinates. Derive this behavior from oracle fixtures rather than assuming the first downbeat is beat zero.
- The reference CLI has two argument-forwarding bugs: `predict()` ignores its `default_values` argument, and `--render-config` reads undefined `rendering_config`. Do not reproduce these in the Rust API.
- `np.float32` buffers and 1e-6 onset grouping affect close parity. Prefer f32 inference and stable sorting; compare with tolerances rather than exact byte equality.
- Source code is GPLv3. README states model/data assets use CC BY-NC-SA 4.0; review whether the crate may redistribute the checkpoint, especially for commercial callers.

## 9) Recommended next steps for the next agent

1. **Lock the two output contracts and the loudness policy.** Recommended defaults: return a `TempoCurve` plus note timings; support baked-timing MIDI first; make tempo-meta-track export optional. For Python parity, retain loudness-direction **inputs only**. If the user means no loudness parsing at all, use an explicit `ZeroLoudnessInputs` mode and document changed output.
2. **Create a Python oracle before Rust.** Use the conda environment and the existing uncommitted compatibility fixes. On 5–10 real MusicXML scores (4/4, 3/4, 6/8, 2/4, chords, ties, time-signature changes, slurs, fermatas, tempo directions, and dynamics), dump:
   - ordered score note IDs/onsets/durations/pitches;
   - the 38-wide basis and names;
   - onset group indices;
   - raw and post-clipped tempo outputs;
   - decoded note on/off seconds.
   Include both full-input and zero-loudness variants. Store bulky arrays as NPZ/binary plus JSON metadata, not Markdown.
3. **Export weights once.** Add a development-only `tools/export_weights.py` that reads the `.pth` and config and writes safetensors (or flat f32 + JSON). Preserve config-order names, input mean/std, output mean/std, both GRU directions, dense, and output weights. The tempo-only crate may drop velocity output rows, but must not drop shared GRU/dense weights.
4. **Scaffold the library.** Suggested modules: `lib.rs` (API/errors), `model.rs` (weights + f32 BiGRU inference), `score.rs` (IR + MusicXML conversion/timeline), `features.rs` (config-driven basis), `tempo.rs` (grouping/rescale/decode), `midi.rs` (writer). Expose roughly:
   - `TempoRenderer::from_files(config, weights)`
   - `TempoRenderer::predict_musicxml(path)`
   - `TempoRenderer::predict_score(&Score)`
   - `TempoPerformance::{tempo_curve, notes}` and `write_midi(..., MidiOptions)`.
5. **Validate model inference independently of parsing.** Feed dumped basis matrices into Rust first. Require close agreement on `beat_period_standardized` before adding MusicXML complexity. Then test the simplified onset-only tempo decode against dumped full-codec timing.
6. **Implement the smallest score/feature subset.** Use pinned `musicxml` (the prior analysis suggests 1.1.x) to obtain typed XML elements. Build a minimal semantic IR: tied-note onsets/durations in divisions and beats, time signatures/measures, note articulations, slurs, fermatas, and the configured tempo/loudness direction spans. Reproduce `backup`/`forward`, `chord`, divisions changes, ties, and part merging. Do not port partitura's generic class hierarchy.
7. **Implement config-driven features.** For the bundled config, the only potentially nonzero supported columns are linear pitch, duration, configured tempo directions (`andante`, `andantino`, `lento`, `tempo_decr`), accent/staccato, two slur ramps, fermata, configured metrical positions, and—only in parity mode—the eight configured loudness columns. Preserve zero-fill for powers and all other names. For exact current-render parity, also preserve zero grace columns.
8. **Add MIDI in two stages.** First reproduce partitura: fixed 500000 µs/quarter, PPQ 480, note-on/off ticks from seconds, fixed velocity, and basic overlap sanitization. Then optionally add a `TempoMap` writer using score-quarter ticks and the `beat_type` conversion. Do not claim tempo-map mode is timing-identical for sustained notes without a dedicated test.
9. **Acceptance gates.** `cargo test` covers model-only, feature-only, timing-only, and end-to-end goldens; no Python/Torch/partitura runtime dependency; no dynamics API; real-score onset error target <= 1e-4 s (or within one MIDI tick); document any intentional zero-loudness divergence and add a small example showing use as a library.
10. **If parity fails, debug in this order:** input column order -> zero-filled names -> onset grouping/beat map -> GRU gate order/direction concatenation -> output normalization -> clipping/rescale -> note sorting/timing. Avoid tuning the model to hide parser or feature bugs.

## 10) Minimal edit surface

- Likely files to change/add in the target workspace:
  - `Cargo.toml`, `src/lib.rs`, `src/model.rs`, `src/score.rs`, `src/features.rs`, `src/tempo.rs`, `src/midi.rs`.
  - `tools/export_weights.py` and `tools/dump_oracle.py` (development-only).
  - `tests/model_golden.rs`, `tests/feature_golden.rs`, `tests/tempo_golden.rs`, small MusicXML fixtures and compact expected arrays.
  - `examples/render_tempo.rs`, README usage/license notes.
- Likely dependencies: `musicxml` (pinned), `midly`, `serde`/`serde_json`, `thiserror`, a small f32 tensor approach such as `ndarray`, and `safetensors` if used. Avoid a mandatory ONNX Runtime native dependency unless generic-model support becomes a requirement.
- Nearby modules that should probably NOT be touched:
  - Python `PerformanceCodec.encode`, `tempo_by_average`, `tempo_by_derivative`, `monotonize_times`, dynamics codecs, `data.py`, `train.py`, dataset/match loaders, and partitura itself.
  - Existing user modifications in the source checkout. Treat Python as an oracle, not as the implementation to clean up.

## 11) Omitted but related context

- `basismixer/data.py`, `parse_tsv_alignment.py`, `predictive_models/train.py`, `bin/train_model_example.py`, `bin/load_data_example.py`, `bin/load_alignment_example.py`: training/data preparation only.
- `basismixer/assets/perfwise_insertions_deletions.ods`, model training outputs, optimizer state: not needed for inference.
- `bin/test_predictive_models.py`, `bin/test_model_save_load.py`: generic model smoke tests, not tempo goldens; they also use outdated NumPy idioms.
- `docs/agent-analysis-2026-12-28.md`: useful plain-language overview but duplicates the attached analysis and is not needed once this report is read.
- `out/String Orchestra 15e.mid`: evidence for fixed-tempo serialization only; no matching input score, so excluded.
- External partitura `importmusicxml.py`, `directions.py`, `utils/music.py`, `io/exportmidi.py`: important references, but large and outside the source repo. Use the pinned installed package or fetch exact 1.3.0 sources when implementing; do not pack all of site-packages.
- Binary `.pth` weights and any future real-score corpus: supply separately to the implementation agent; they are intentionally not embedded in the Markdown bundle.

## 12) Repomix bundle contents

- Bundle path: `.context/handoff-bundle.md` (generated from `/Users/mbrowne/_temp/basismixer`).
- Exact intended includes:
  - `basismixer/__init__.py` — asset locations.
  - `basismixer/performance_codec.py` — tempo decode and coupled codec context.
  - `basismixer/predictive_models/base.py` — model assembly and prediction semantics.
  - `basismixer/predictive_models/architectures.py` — exact inference architecture.
  - `basismixer/utils/music.py` — score loading and onset grouping.
  - `basismixer/utils/rendering.py` — defaults, clipping, output-name expansion.
  - `basismixer/utils/generic.py` — small clipping helper.
  - `bin/render_performance.py` — end-to-end render entrypoint.
  - `basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise/config.json` — model contract.
  - `requirements.txt` — oracle dependencies.
  - `README.md` — usage and licensing.
  - `tmp/rust-migration-analysis.md` — prior architecture/crate analysis.
- Exclusions are the training/data files, generic tests, docs duplicate, generated MIDI, caches, virtual environments, the binary checkpoint, and all unrelated repository content. The bundle is capped at roughly 48k tokens; this report is additional and the combined package should remain below the 64k-token target.