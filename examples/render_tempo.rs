//! Render a MusicXML score to tempo-map MIDI.
//!
//! Usage:
//!     cargo run --example render_tempo -- input.musicxml output.mid

use std::path::PathBuf;

use rubato_generator::{write_midi, MidiOptions, TempoRenderer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: render_tempo <input.musicxml> <output.mid>")?;
    let output = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: render_tempo <input.musicxml> <output.mid>")?;

    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
    let renderer = TempoRenderer::from_files(
        assets.join("model_config.json"),
        assets.join("model.safetensors"),
    )?;
    let (score, performance) = renderer.predict_musicxml(&input)?;
    write_midi(&score, &performance, MidiOptions::default(), &output)?;
    println!(
        "wrote {} notes from {} source parts to {} ({} tempo sections)",
        score.notes.len(),
        score.parts.len(),
        output.display(),
        rubato_generator::TempoMap::new(&score, &performance, MidiOptions::default().ppq)
            .sections
            .len()
    );
    Ok(())
}
