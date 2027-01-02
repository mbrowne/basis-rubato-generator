//! Compact parity oracle for the pre-pipeline `write_midi_bytes` output.
//!
//! The expected FNV-1a fingerprints were recorded from the writer before the
//! session/event-buffer refactor. They make the requirement that the
//! convenience API keep its exact output executable without committing binary
//! MIDI fixtures.

use rubato_generator::{write_midi_bytes, MidiOptions, Score, TempoRenderer};

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn fingerprint(fixture: &str, mode: rubato_generator::MidiTempoMode) -> u64 {
    let renderer = renderer();
    let score = Score::load_musicxml(format!(
        "{}/tests/fixtures/{fixture}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let options = MidiOptions {
        mode,
        ..MidiOptions::default()
    };
    let bytes = write_midi_bytes(&score, &performance, options).unwrap();
    fnv1a(&bytes)
}

#[test]
fn writer_output_matches_pre_pipeline_fingerprints() {
    assert_eq!(
        fingerprint("synthetic-directions.musicxml", Default::default()),
        0x6327_3d16_edd8_1ac7
    );
    assert_eq!(
        fingerprint("string-quartet.musicxml", Default::default()),
        0xab19_c402_29dc_ccf2
    );
}

#[test]
fn baked_writer_output_matches_pre_pipeline_fingerprints() {
    use rubato_generator::MidiTempoMode;
    assert_eq!(
        fingerprint("synthetic-directions.musicxml", MidiTempoMode::BakedTiming),
        0x9c54_cffc_146e_0e6a
    );
    assert_eq!(
        fingerprint("string-quartet.musicxml", MidiTempoMode::BakedTiming),
        0x46e8_abc7_d6f9_4382
    );
}
