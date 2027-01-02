# basis-rubato-generator

`basis-rubato-generator` is a Rust, tempo-only port of much of [basismixer](https://github.com/OFAI/basismixer). It turns a MusicXML score into an expressive tempo performance and writes the result as MIDI. It does not implement basismixer's dynamics prediction.

The crate runs without a Python, PyTorch, or partitura runtime. It includes:

- MusicXML score parsing, including tempo and loudness directions, ties, slurs, fermatas, grace notes, and articulations;
- config-driven extraction of basismixer-compatible onset basis features;
- pure-Rust BiGRU inference for `beat_period_standardized` using exported safetensors weights;
- tempo decoding and score-relative note timing; and
- format-1 MIDI output with a conductor track and one track per source score part, split into separate staff tracks for multi-staff parts, preserving part/staff names, instruments, channels, and programs where supplied;
- either a section-average tempo map or fixed-tempo baked timing; and
- an opt-in `RenderSession` pipeline with a caller-processable event buffer and optional measure-sized views over one cached full-score inference.

## Requirements

- Rust 2021 edition or newer tooling supported by the crate;
- a MusicXML score; and
- the model configuration and weights in `assets/`.

## Quick start

Render a MusicXML score to tempo-map MIDI with the bundled model:

```bash
cargo run --example render_tempo -- input.musicxml output.mid
```

For example, using the committed synthetic fixture:

```bash
cargo run --example render_tempo -- \
  tests/fixtures/synthetic-directions.musicxml \
  /tmp/synthetic.mid
```

The example prints the number of notes, source parts, and tempo sections written. The default MIDI settings are tempo-map mode, 480 PPQ, and velocity 55. Track 0 is the conductor track; each subsequent track preserves one source score part, or one staff of a multi-staff part, including its name and instrument metadata where available.

## Library usage

```rust,no_run
use rubato_generator::{write_midi, MidiOptions, TempoRenderer};

fn main() -> rubato_generator::Result<()> {
    let renderer = TempoRenderer::from_files(
        "assets/model_config.json",
        "assets/model.safetensors",
    )?;

    let (score, performance) = renderer.predict_musicxml("score.musicxml")?;
    write_midi(&score, &performance, MidiOptions::default(), "out.mid")?;
    Ok(())
}
```

`MidiOptions::default()` writes a tempo map whose section boundaries come from the score's tempo markings. Each section receives the constant tempo that preserves the model's realized average timing over that section. To instead keep a fixed 120 BPM tempo and bake the predicted timing into note ticks, set `MidiOptions::mode` to `MidiTempoMode::BakedTiming`.

The main public entry points are:

- `TempoRenderer::predict_musicxml` for end-to-end MusicXML inference;
- `TempoRenderer::predict_score` for an already parsed `Score`;
- `TempoModel::predict_tempo` for tempo inference from onset-basis rows;
- `write_midi` / `write_midi_bytes` for MIDI output;
- `RenderSession` for the opt-in whole-score pipeline and optional measure views;
- `TempoMap` / `TempoSection` for inspecting the generated tempo map.

## Pipeline sessions

When another component needs to process tempo-adjusted notes before the final
MIDI exists, use `RenderSession`. A session parses once, runs basis extraction,
model inference, and tempo decoding exactly once, builds one global tempo map,
and exposes an owned, absolute-tick event buffer. `finish()` performs the only
MIDI serialization; no intermediate `.mid` bytes or temporary files are needed.

The whole-score path is the fast path:

```rust,no_run
use midly::MidiMessage;
use rubato_generator::{EventKind, MidiOptions, RenderSession, TempoRenderer, TrackEvent};

# fn main() -> rubato_generator::Result<()> {
let renderer = TempoRenderer::from_files(
    "assets/model_config.json",
    "assets/model.safetensors",
)?;
let mut session =
    RenderSession::from_musicxml(&renderer, "score.musicxml", MidiOptions::default())?;

for track in session.tracks_mut() {
    let channel = track.channel();
    for event in track.events_mut() {
        if let EventKind::Midi {
            message: MidiMessage::NoteOn { vel, .. },
            ..
        } = &mut event.kind
        {
            *vel = midly::num::u7::from_int_lossy(72);
        }
    }
    track.push_event(TrackEvent::midi(
        0,
        channel,
        MidiMessage::Controller {
            controller: midly::num::u7::from_int_lossy(1),
            value: midly::num::u7::from_int_lossy(64),
        },
    ));
}

let midi: Vec<u8> = session.finish()?;
# Ok(())
# }
```

`TrackId` is the stable source identity `(part_index, staff)`; output track
position is only an implementation detail. Note events carry a `NoteId` that
indexes `Score::notes`, so callers can use source part/staff/measure/pitch
metadata instead of track position.

For callers that need measure-sized units, the same session can be processed
one measure at a time:

```rust,no_run
use rubato_generator::{MidiOptions, RenderSession, TempoRenderer};

# fn main() -> rubato_generator::Result<()> {
let renderer = TempoRenderer::from_files(
    "assets/model_config.json",
    "assets/model.safetensors",
)?;
let score = rubato_generator::Score::load_musicxml("score.musicxml")?;
let mut session = RenderSession::from_score(&renderer, score, MidiOptions::default())?;

for index in 0..session.measure_count() {
    let mut measure = session.measure_mut(index)?;
    // Global absolute ticks are never rebased. carry_in/carry_out expose
    // cross-bar notes without emitting them twice.
    for (track, event) in measure.events_mut() {
        // ... caller processing ...
        let _ = (track, event);
    }
}

let midi: Vec<u8> = session.finish()?;
# Ok(())
# }
```

Measure views are a granularity/composability option, not an inference mode.
The tempo model is bidirectional, so every view is backed by the same
full-score performance; independent per-measure inference would produce
different and non-composable results. Event ownership follows source score
position: a cross-bar note/tie is one logical note owned by its source measure,
and a view may expose lookahead/carry context while committing only its owned
events. Once measure processing begins, `finish()` requires every measure to
have been opened exactly once.

Score structure and inferred performance are immutable after session
construction. Structural score edits require a new session and re-inference;
only the event/timing representation is caller-mutable.

To compare the whole-score writer, whole-score session, and measure-view
orchestration on the synthetic fixture (or a supplied MusicXML path), run:

```bash
cargo run --release --example bench_pipeline -- [input.musicxml]
```

On a development machine, a run over the external `String Orchestra
15e.musicxml` (2,332 notes, 132 measures) showed that model inference dominates
(about 127 ms); writer encoding was about 0.5 ms, while walking all 132
measure views cost about 0.5 ms and produced identical bytes. Measure views
add orchestration overhead; they do not make inference faster.

## Model assets

The bundled files are:

- `assets/model_config.json` — model architecture and the 38 input basis names; and
- `assets/model.safetensors` — exported weights for the shared BiGRU and dense layers, including the tempo output.

The model configuration retains both original outputs, but this crate exposes only `beat_period_standardized`; dynamics prediction is intentionally out of scope.

## Development and verification

Run the test suite and Rust quality checks from the crate root:

```bash
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

The tests compare the Rust implementation against golden outputs generated from the original Python implementation, including model inference, basis extraction, score parsing, tempo decoding, and end-to-end timing. MIDI round-trip tests cover both output modes.

Python tooling under `tools/` is development-only and is used to export model weights and regenerate golden fixtures from basismixer. It is not needed to build or run the crate. See the archived [tempo-map MIDI handoff](docs/plans/tempo-map-midi/HANDOFF.md) for implementation details and oracle-generation notes.

## License

The code in this package is licensed under the GNU General Public License v3 (GPLv3), as declared by `GPL-3.0-or-later` in `Cargo.toml`. See [LICENSE](LICENSE) for the full text. This follows the licensing of the original [basismixer source code](https://github.com/OFAI/basismixer/blob/develop/LICENSE).

The data and sample trained models included in the original basismixer repository are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode). That license also applies to model/data files in this repository that are derived from those basismixer assets, including the bundled trained-model weights. Data and model files usually have (but are not limited to) `.npy`, `.npz`, `.h5`, `.hdf5`, `.pkl`, `.pth`, `.mat`, or `.safetensors` file extensions.

If you want to include any of these data or model files (or a variation or modification thereof), or technology that utilizes them, in a commercial product, please contact [Gerhard Widmer](https://www.jku.at/en/institute-of-computational-perception/about-us/people/gerhard-widmer/) as requested by the original project.

## Acknowledgements

Much of this solution was ported from [basismixer](https://github.com/OFAI/basismixer), an implementation of the [Basis Function Modeling framework for musical expression](http://www.carloscancinochacon.com/documents/online_extras/phd_thesis/basis_function_models.html). We gratefully acknowledge the basismixer authors and contributors whose research, code, and trained demonstration model made this Rust implementation possible.

### Citing the underlying research

The original basismixer README's "Citing this work" section highlights the research behind the Basis Mixer. If you use this port in academic work, please cite the relevant original publications:

* C. E. Cancino-Chacón and M. Grachten (2016) The Basis Mixer: A Computational Romantic Pianist. In *Late Breaking/Demo at the 17th International Society for Music Information Retrieval Conference (ISMIR 2016)*. New York, New York, USA. [(pdf)](http://www.carloscancinochacon.com/documents/extended_abstracts/CancinoGrachten-ISMIR2016-LBD-ext-abstract.pdf)

  ```bibtex
  @inproceedings{CancinoChacon:2016wi,
    Address = {New York, NY, USA},
    Author = {Cancino-Chac{\'o}n, Carlos Eduardo and Grachten, Maarten},
    Booktitle = {Proceedings of the Late Breaking/Demo Session, 17th International Society for Music Information Retrieval Conference (ISMIR 2016)},
    Title = {{The Basis Mixer: A Computational Romantic Pianist}},
    Year = {2016}}
  ```

* C. E. Cancino-Chacón, T. Gadermaier, G. Widmer and M. Grachten (2017) An Evaluation of Linear and Non-linear Models of Expressive Dynamics in Classical Piano and Symphonic Music. *Machine Learning* **106**, 887–909. [(link)](https://doi.org/10.1007/s10994-017-5631-y)

  ```bibtex
  @article{CancinoChaconEtAl:2017,
    Author = {Cancino-Chac{\'o}n, Carlos Eduardo and Gadermaier, Thassilo and Widmer, Gerhard and Grachten, Maarten},
    Journal = {Machine Learning},
    Number = {6},
    Pages = {887--909},
    Title = {{An Evaluation of Linear and Non-linear Models of Expressive Dynamics in Classical Piano and Symphonic Music}},
    Volume = {106},
    doi = {10.1007/s10994-017-5631-y},
    Year = {2017}}
  ```

* C. E. Cancino-Chacón (2018) *Computational Modeling of Expressive Music Performance with Linear and Non-linear Basis Function Models*. PhD thesis. Johannes Kepler University Linz, Austria. [(pdf)](http://www.carloscancinochacon.com/documents/thesis/Cancino-JKU-2018.pdf)

  ```bibtex
  @phdthesis{Cancino2018thesis,
    Address = {Austria},
    Author = {Cancino-Chac\'on, Carlos Eduardo},
    Month = {December},
    School = {Johannes Kepler University Linz},
    Title = {{Computational Modeling of Expressive Music Performance with Linear and Non-linear Basis Function Models}},
    Year = {2018}}
  ```

The original basismixer research received funding from the European Research Council (ERC) under the European Union's Horizon 2020 research and innovation programme under grant agreement No. 670035 (project [*Con Espressione*](https://www.jku.at/en/institute-of-computational-perception/research/projects/con-espressione/)).

<p align="center">
  <img src="https://www.jku.at/fileadmin/_processed_/4/3/csm_erc_eu_8b7e33136b.png" alt="European Research Council and European Union funding logos" />
</p>
