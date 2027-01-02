//! Compare the existing whole-score writer, an identity whole-score session,
//! and identity measure-at-a-time processing.
//!
//! Usage:
//!     cargo run --release --example bench_pipeline -- [input.musicxml]
//!
//! Without an argument the committed synthetic fixture is used. The external
//! real-score path is accepted as an argument; it is never required.

use std::path::PathBuf;
use std::time::Instant;

use rubato_generator::{write_midi_bytes, MidiOptions, RenderSession, Score, TempoRenderer};

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/synthetic-directions.musicxml")
        });

    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
    let renderer = TempoRenderer::from_files(
        assets.join("model_config.json"),
        assets.join("model.safetensors"),
    )?;
    let options = MidiOptions::default();

    let start = Instant::now();
    let score = Score::load_musicxml(&input)?;
    let parse_ms = elapsed_ms(start);

    let start = Instant::now();
    let performance = renderer.predict_score(&score)?;
    let inference_ms = elapsed_ms(start);

    let start = Instant::now();
    let writer_bytes = write_midi_bytes(&score, &performance, options)?;
    let writer_ms = elapsed_ms(start);

    let start = Instant::now();
    let session = RenderSession::from_score(&renderer, score.clone(), options)?;
    let session_build_ms = elapsed_ms(start);
    let note_count = session.notes().len();
    let measure_count = session.measure_count();
    let start = Instant::now();
    let session_bytes = session.finish()?;
    let session_finish_ms = elapsed_ms(start);

    let start = Instant::now();
    let mut session = RenderSession::from_score(&renderer, score, options)?;
    let measure_build_ms = elapsed_ms(start);
    let start = Instant::now();
    for index in 0..session.measure_count() {
        let mut measure = session.measure_mut(index)?;
        for (_track, _event) in measure.events_mut() {}
    }
    let measure_walk_ms = elapsed_ms(start);
    let start = Instant::now();
    let measure_bytes = session.finish()?;
    let measure_finish_ms = elapsed_ms(start);

    assert_eq!(writer_bytes, session_bytes);
    assert_eq!(writer_bytes, measure_bytes);

    println!("input: {}", input.display());
    println!("notes: {note_count}");
    println!("measures: {measure_count}");
    println!("parse:                 {parse_ms:9.3} ms");
    println!("inference (shared):    {inference_ms:9.3} ms");
    println!("writer encode:         {writer_ms:9.3} ms");
    println!("session build:         {session_build_ms:9.3} ms");
    println!("session finish:        {session_finish_ms:9.3} ms");
    println!("measure build:         {measure_build_ms:9.3} ms");
    println!("measure walk:          {measure_walk_ms:9.3} ms");
    println!("measure finish:        {measure_finish_ms:9.3} ms");
    Ok(())
}
