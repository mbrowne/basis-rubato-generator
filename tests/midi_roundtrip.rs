use std::collections::{HashMap, VecDeque};

use midly::{MetaMessage, MidiMessage, Smf, TrackEventKind};
use rubato_generator::tempo_map::TempoMap;
use rubato_generator::{write_midi_bytes, MidiOptions, MidiTempoMode, Score, TempoRenderer};

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

#[derive(Debug)]
struct Reconstructed {
    notes: Vec<(u8, f64, f64)>,
    tempo_events: Vec<(u64, u32)>,
    time_signatures: Vec<(u8, u8)>,
}

fn tick_to_seconds(tick: u64, tempo_events: &[(u64, u32)], ppq: u16) -> f64 {
    let mut current_tick = 0_u64;
    let mut current_mpq = 500_000_u32;
    let mut seconds = 0.0_f64;
    for &(event_tick, mpq) in tempo_events {
        if event_tick > tick {
            break;
        }
        seconds +=
            (event_tick - current_tick) as f64 * current_mpq as f64 / (ppq as f64 * 1_000_000.0);
        current_tick = event_tick;
        current_mpq = mpq;
    }
    seconds + (tick - current_tick) as f64 * current_mpq as f64 / (ppq as f64 * 1_000_000.0)
}

fn reconstruct(bytes: &[u8]) -> (Reconstructed, u16) {
    let smf = Smf::parse(bytes).unwrap();
    let ppq = match smf.header.timing {
        midly::Timing::Metrical(ppq) => ppq.as_int(),
        _ => panic!("expected metrical timing"),
    };
    assert_eq!(smf.tracks.len(), 1);

    let mut absolute = Vec::new();
    let mut tick = 0_u64;
    for event in &smf.tracks[0] {
        tick += event.delta.as_int() as u64;
        absolute.push((tick, &event.kind));
    }

    let mut tempo_events = Vec::new();
    let mut time_signatures = Vec::new();
    let mut active: HashMap<u8, VecDeque<(u64, f64)>> = HashMap::new();
    let mut notes = Vec::new();
    for &(event_tick, kind) in &absolute {
        match kind {
            TrackEventKind::Meta(MetaMessage::Tempo(mpq)) => {
                tempo_events.push((event_tick, mpq.as_int()));
            }
            TrackEventKind::Meta(MetaMessage::TimeSignature(beats, beat_type, _, _)) => {
                time_signatures.push((*beats, *beat_type));
            }
            TrackEventKind::Midi { message, .. } => match message {
                MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                    let seconds = tick_to_seconds(event_tick, &tempo_events, ppq);
                    active
                        .entry(key.as_int())
                        .or_default()
                        .push_back((event_tick, seconds));
                }
                MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                    if let Some((on_tick, on_seconds)) =
                        active.get_mut(&key.as_int()).and_then(VecDeque::pop_front)
                    {
                        let off_seconds = tick_to_seconds(event_tick, &tempo_events, ppq);
                        let _ = on_tick;
                        notes.push((key.as_int(), on_seconds, off_seconds));
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    (
        Reconstructed {
            notes,
            tempo_events,
            time_signatures,
        },
        ppq,
    )
}

fn assert_notes_match(
    reconstructed: &[(u8, f64, f64)],
    score: &Score,
    performance: &rubato_generator::TempoPerformance,
    tolerance: f64,
) {
    let mut expected: Vec<(u8, f64, f64)> = score
        .notes
        .iter()
        .enumerate()
        .map(|(index, note)| {
            let timing = performance.notes[index];
            (note.pitch, timing.onset, timing.onset + timing.duration)
        })
        .collect();
    expected.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.total_cmp(&right.1))
            .then(left.2.total_cmp(&right.2))
    });

    let mut actual = reconstructed.to_vec();
    actual.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.total_cmp(&right.1))
            .then(left.2.total_cmp(&right.2))
    });
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual.0, expected.0, "note {index} pitch");
        assert!(
            (actual.1 - expected.1).abs() <= tolerance,
            "note {index} onset: MIDI {} vs model {} (error {})",
            actual.1,
            expected.1,
            (actual.1 - expected.1).abs()
        );
        assert!(
            (actual.2 - expected.2).abs() <= tolerance,
            "note {index} offset: MIDI {} vs model {} (error {})",
            actual.2,
            expected.2,
            (actual.2 - expected.2).abs()
        );
    }
}

#[test]
fn tempo_map_roundtrip_preserves_model_timing() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let options = MidiOptions::default();
    let bytes = write_midi_bytes(&score, &performance, options).unwrap();
    let (reconstructed, ppq) = reconstruct(&bytes);

    assert!(reconstructed.tempo_events.len() >= 2);
    let first_mpq = reconstructed.tempo_events[0].1;
    assert!(
        reconstructed
            .tempo_events
            .iter()
            .any(|&(_, mpq)| mpq != first_mpq),
        "expected multiple distinct tempo events"
    );
    assert!(reconstructed
        .time_signatures
        .iter()
        .any(|&(beats, denominator)| beats == 4 && denominator == 2));
    assert!(reconstructed
        .time_signatures
        .iter()
        .any(|&(beats, denominator)| beats == 6 && denominator == 3));

    let max_mpq = reconstructed
        .tempo_events
        .iter()
        .map(|&(_, mpq)| mpq)
        .max()
        .unwrap();
    let tolerance = 0.5 * max_mpq as f64 / (ppq as f64 * 1_000_000.0) + 1e-6;
    assert_notes_match(&reconstructed.notes, &score, &performance, tolerance);

    // A note must cross a section boundary to exercise the cross-boundary
    // note-off formula.
    let tempo_map = TempoMap::new(&score, &performance, options.ppq);
    let crosses_boundary = score.notes.iter().any(|note| {
        tempo_map.sections.iter().any(|section| {
            note.start < section.end_quarter && note.start + note.duration > section.end_quarter
        })
    });
    assert!(crosses_boundary);
}

#[test]
fn baked_mode_uses_one_fixed_tempo_and_matches_model_timing() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let options = MidiOptions {
        mode: MidiTempoMode::BakedTiming,
        ppq: 480,
        velocity: 55,
    };
    let bytes = write_midi_bytes(&score, &performance, options).unwrap();
    let (reconstructed, ppq) = reconstruct(&bytes);

    assert_eq!(reconstructed.tempo_events, vec![(0, 500_000)]);
    let tolerance = 0.5 * 500_000.0 / (ppq as f64 * 1_000_000.0) + 1e-6;
    assert_notes_match(&reconstructed.notes, &score, &performance, tolerance);
}

#[test]
fn default_options_are_tempo_map_480_ppq_velocity_55() {
    let options = MidiOptions::default();
    assert_eq!(options.mode, MidiTempoMode::TempoMap);
    assert_eq!(options.ppq, 480);
    assert_eq!(options.velocity, 55);
}
