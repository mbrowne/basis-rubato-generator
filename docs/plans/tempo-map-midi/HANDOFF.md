# Tempo-Map MIDI Handoff

Date: 2026-12-30
Branch: `initial-plan`
Status: all four planned increments are implemented, tested, and committed.

## What was completed

| Commit | Scope |
| --- | --- |
| `f68918d` | MusicXML Score IR/parser, measures/time signatures, tempo/loudness directions, slurs, fermatas, ties, articulations, beat map, score oracle fixtures/tests |
| `e4066fa` | Config-driven 38-column basis extraction and feature parity tests |
| `a77da0d` | `TempoRenderer`, end-to-end inference, `TempoMap`/`TempoSection`, `TempoPerformance::seconds_at_beat` |
| `f140f4f` | `midly` format-0 MIDI writer, tempo-map and baked modes, round-trip tests, `examples/render_tempo.rs` |

The implementation follows the plan's **option A** policy:

- Score tempo markings define section boundaries.
- Each section's emitted tempo is the model's realized average tempo over that section.
- Notes are re-expressed relative to the section's constant tempo, so tempo is not applied twice.
- Baked-timing MIDI remains available for compatibility/testing.

## How to run

From the crate root:

```bash
# Tests and quality gates
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings

# Example: MusicXML -> tempo-map MIDI
cargo run --example render_tempo -- input.musicxml output.mid

# Concrete fixture
cargo run --example render_tempo -- \
  tests/fixtures/synthetic-directions.musicxml \
  /tmp/synthetic.mid
```

The example loads `assets/model_config.json` and `assets/model.safetensors`, writes format-0 MIDI with 480 PPQ and velocity 55, and prints note/tempo-section counts.

## Public API

### Rendering

- `TempoRenderer::from_files(config, weights)`
- `TempoRenderer::predict_score(&Score) -> TempoPerformance`
- `TempoRenderer::predict_musicxml(path) -> (Score, TempoPerformance)`

`predict_score` wires:

```text
compute_basis
  -> group_onsets
  -> aggregate_onsetwise
  -> TempoModel::predict_tempo
  -> decode_tempo
```

### Tempo maps

- `TempoMap::new(&Score, &TempoPerformance, ppq)`
- `TempoMap::section_index_at_quarter(quarter)`
- `TempoMap::event_tick(quarter, seconds)`
- `TempoSection` exposes section boundaries, model seconds, average `microseconds_per_quarter`, and tempo-event tick.

Section boundaries come from score tempo-direction starts, plus quarter 0 and `Score::end_quarter`. Zero-length sections are skipped and MPQ is clamped to MIDI's 24-bit range.

### MIDI

- `write_midi(&Score, &TempoPerformance, MidiOptions, path)`
- `write_midi_bytes(&Score, &TempoPerformance, MidiOptions) -> Vec<u8>`
- `MidiTempoMode::{TempoMap, BakedTiming}`
- `MidiOptions { mode, ppq, velocity }`, defaulting to `TempoMap`, 480, 55.

Tempo-map mode emits section tempo events and time signatures. Baked mode emits one `set_tempo(500000)` at tick 0 and places notes with:

```text
tick = round(seconds * ppq * 1_000_000 / 500_000)
```

## Important implementation details

- **Units matter.** `Score` note positions are unshifted quarter notes. `Score::beat_map` maps quarters to time-signature beats and applies partitura's first-measure anacrusis correction. Partitura's raw `start.t` values are division-based, while its `quarter_map` also includes the anacrusis shift; oracle conversion must account for both.
- **Ties.** Tie matching follows partitura: global by pitch within a part, stop before start, notes with `tie_prev` omitted, duration accumulated through `tie_next`.
- **Directions.** Constant-direction end assignment is per part. Numeric metronome marks are retained for section boundaries but excluded from tempo basis columns. Reset tempo directions resolve their reference constant tempo.
- **Feature quirks preserved for parity.**
  - `pitch^2`, `pitch^3`, and grace columns are intentionally zero.
  - Partitura's dynamic-direction second `if/else` quirk is mirrored: dynamic tempo also searches for the next constant loudness direction.
  - `articulation_feature` and `metrical_feature` index rows in `part.notes_tied` order; most other features use onset/pitch-sorted note-array order. Tests account for this.
- **MIDI.** Same-pitch overlaps are shortened. Note-offs are never emitted before their note-ons. Time signatures use `beat_type.trailing_zeros()` for the MIDI denominator exponent.

## Verification status

`cargo test`, `cargo fmt --check`, and `cargo clippy -D warnings` all pass.

Coverage includes:

- model inference goldens;
- tempo grouping/rescale/decode goldens;
- score parser goldens for string quartet and the synthetic direction fixture;
- notewise and per-onset basis goldens;
- end-to-end Python timing parity;
- tempo-section construction, cross-boundary note-offs, and endpoint extrapolation;
- MIDI round trips for both tempo-map and baked modes.

One external real score was also checked:

```text
/Users/mbrowne/dev/mockup-naturalizer/initial-poc/test-input/String Orchestra 15e.musicxml
```

Results against the Python oracle:

- 2,358 notes, 132 measures, 23 time signatures, 12 tempo directions, 367 loudness directions, 176 slurs, 4 fermatas.
- Max onsetwise basis error: `1.91e-6`.
- Max end-to-end onset error: `1.53e-5 s`.
- Max end-to-end duration error: `5.36e-7 s`.

The real-score check was development-only; it is not a committed test because the score and its oracle live outside this repository.

## Oracle tooling

The Rust crate has **no Python/Torch/partitura runtime dependency**. Python is only for regenerating development goldens:

```bash
PYTHONPATH=/Users/mbrowne/_temp/basismixer \
/opt/homebrew/Caskroom/miniconda/base/envs/basismixer/bin/python \
  tools/dump_oracle.py \
  --model-dir /Users/mbrowne/_temp/basismixer/basismixer/assets/sample_models/vienna_4x22_velocity_trend-beat_period_standardized-onsetwise \
  --score tests/fixtures/synthetic-directions.musicxml \
  --out tests/data/synthetic_score_golden.json
```

`--no-basis` omits the notewise/onsetwise matrices for large scores. Committed goldens:

- `tests/data/score_golden.json`
- `tests/data/synthetic_score_golden.json`

## Key files

- `src/score.rs` — MusicXML parser and score IR
- `src/features.rs` — config-driven basis extraction
- `src/model.rs` — pure-Rust BiGRU inference
- `src/tempo.rs` — onset grouping, tempo decode, `seconds_at_beat`
- `src/renderer.rs` — end-to-end renderer
- `src/tempo_map.rs` — section-average tempo map
- `src/midi.rs` — MIDI writer
- `tools/dump_oracle.py`, `tools/export_weights.py` — development-only oracle/export tools
- `tests/` — model, tempo, score, feature, tempo-map, and MIDI round-trip coverage
- `examples/render_tempo.rs` — library usage example

## Known gaps / next steps

1. **Broaden real-score coverage.** Current committed goldens are small fixtures; only one large real score was checked. Consider adding a licensed, compact real fixture and committing its oracle.
2. **Check `sf` semantics on real scores.** The parser treats `<sf>` as an impulsive loudness direction to satisfy the plan, while the installed partitura's dynamic-direction parsing may drop it. No current fixture/real score exercised this difference.
3. **Review MIDI edge cases.** Event deltas larger than MIDI's 28-bit limit return `Error::Midi`; same-pitch sanitization is covered only by simple fixtures.
4. **Add README/usage/license notes.** The crate currently has no README. The original handoff noted source GPLv3 and model/data assets CC BY-NC-SA 4.0; review redistribution implications before publishing.
5. **Consider cleaning up error semantics.** MIDI file writes currently use `Error::Read`; a dedicated write/IO error would be clearer but would change the public error enum.

## Working-tree note

The following were already present and were intentionally not included in the four commits:

- deleted root `HANDOFF.md` and `handoff-bundle.md`;
- untracked `docs/` containing the archived initial handoff and bundle.

These new handoff notes are under `docs/plans/tempo-map-midi/HANDOFF.md`.