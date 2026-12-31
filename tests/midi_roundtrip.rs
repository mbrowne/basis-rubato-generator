use std::collections::{HashMap, VecDeque};

use midly::{Format, MetaMessage, MidiMessage, Smf, Track, TrackEventKind};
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
    tracks: Vec<ReconstructedTrack>,
    tempo_events: Vec<(u64, u32)>,
    time_signatures: Vec<(u8, u8)>,
}

#[derive(Debug, Default)]
struct ReconstructedTrack {
    name: Option<String>,
    instrument_name: Option<String>,
    programs: Vec<(u64, u8, u8)>,
    note_channels: Vec<u8>,
    notes: Vec<(u8, f64, f64)>,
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

fn absolute_events<'a, 'b>(track: &'a Track<'b>) -> Vec<(u64, &'a TrackEventKind<'b>)> {
    let mut absolute = Vec::new();
    let mut tick = 0_u64;
    for event in track {
        tick += event.delta.as_int() as u64;
        absolute.push((tick, &event.kind));
    }
    absolute
}

fn reconstruct(bytes: &[u8]) -> (Reconstructed, u16) {
    let smf = Smf::parse(bytes).unwrap();
    assert_eq!(smf.header.format, Format::Parallel);
    assert!(
        smf.tracks.len() >= 2,
        "expected a conductor track and at least one part track"
    );
    let ppq = match smf.header.timing {
        midly::Timing::Metrical(ppq) => ppq.as_int(),
        _ => panic!("expected metrical timing"),
    };

    let mut tempo_events = Vec::new();
    let mut time_signatures = Vec::new();
    for (event_tick, kind) in absolute_events(&smf.tracks[0]) {
        match kind {
            TrackEventKind::Meta(MetaMessage::Tempo(mpq)) => {
                tempo_events.push((event_tick, mpq.as_int()));
            }
            TrackEventKind::Meta(MetaMessage::TimeSignature(beats, beat_type, _, _)) => {
                time_signatures.push((*beats, *beat_type));
            }
            _ => {}
        }
    }

    let tracks: Vec<ReconstructedTrack> = smf
        .tracks
        .iter()
        .skip(1)
        .map(|track| reconstruct_track(track, &tempo_events, ppq))
        .collect();
    let notes = tracks
        .iter()
        .flat_map(|track| track.notes.clone())
        .collect();

    (
        Reconstructed {
            notes,
            tracks,
            tempo_events,
            time_signatures,
        },
        ppq,
    )
}

fn reconstruct_track(
    track: &Track<'_>,
    tempo_events: &[(u64, u32)],
    ppq: u16,
) -> ReconstructedTrack {
    let mut reconstructed = ReconstructedTrack::default();
    let mut active: HashMap<u8, VecDeque<(u64, f64)>> = HashMap::new();

    for (event_tick, kind) in absolute_events(track) {
        match kind {
            TrackEventKind::Meta(MetaMessage::TrackName(name)) => {
                reconstructed.name = Some(String::from_utf8_lossy(name).into_owned());
            }
            TrackEventKind::Meta(MetaMessage::InstrumentName(name)) => {
                reconstructed.instrument_name = Some(String::from_utf8_lossy(name).into_owned());
            }
            TrackEventKind::Midi { channel, message } => {
                let channel = channel.as_int();
                match message {
                    MidiMessage::ProgramChange { program } => {
                        reconstructed
                            .programs
                            .push((event_tick, channel, program.as_int()));
                    }
                    MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                        reconstructed.note_channels.push(channel);
                        let seconds = tick_to_seconds(event_tick, tempo_events, ppq);
                        active
                            .entry(key.as_int())
                            .or_default()
                            .push_back((event_tick, seconds));
                    }
                    MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                        reconstructed.note_channels.push(channel);
                        if let Some((_on_tick, on_seconds)) =
                            active.get_mut(&key.as_int()).and_then(VecDeque::pop_front)
                        {
                            let off_seconds = tick_to_seconds(event_tick, tempo_events, ppq);
                            reconstructed
                                .notes
                                .push((key.as_int(), on_seconds, off_seconds));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    reconstructed
}

fn assert_note_sets_match(
    actual: &[(u8, f64, f64)],
    expected: &[(u8, f64, f64)],
    tolerance: f64,
    context: &str,
) {
    let mut expected = expected.to_vec();
    expected.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.total_cmp(&right.1))
            .then(left.2.total_cmp(&right.2))
    });

    let mut actual = actual.to_vec();
    actual.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.total_cmp(&right.1))
            .then(left.2.total_cmp(&right.2))
    });
    assert_eq!(actual.len(), expected.len(), "{context}: note count");
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual.0, expected.0, "{context}: note {index} pitch");
        assert!(
            (actual.1 - expected.1).abs() <= tolerance,
            "{context}: note {index} onset: MIDI {} vs model {} (error {})",
            actual.1,
            expected.1,
            (actual.1 - expected.1).abs()
        );
        assert!(
            (actual.2 - expected.2).abs() <= tolerance,
            "{context}: note {index} offset: MIDI {} vs model {} (error {})",
            actual.2,
            expected.2,
            (actual.2 - expected.2).abs()
        );
    }
}

fn assert_notes_match(
    reconstructed: &[(u8, f64, f64)],
    score: &Score,
    performance: &rubato_generator::TempoPerformance,
    tolerance: f64,
) {
    let expected: Vec<(u8, f64, f64)> = score
        .notes
        .iter()
        .enumerate()
        .map(|(index, note)| {
            let timing = performance.notes[index];
            (note.pitch, timing.onset, timing.onset + timing.duration)
        })
        .collect();
    assert_note_sets_match(reconstructed, &expected, tolerance, "all parts");
}

fn assert_part_tracks_match(
    tracks: &[ReconstructedTrack],
    score: &Score,
    performance: &rubato_generator::TempoPerformance,
    tolerance: f64,
) {
    assert_eq!(tracks.len(), score.parts.len(), "part track count");
    for (part_index, (track, part)) in tracks.iter().zip(&score.parts).enumerate() {
        let expected: Vec<(u8, f64, f64)> = score
            .notes
            .iter()
            .enumerate()
            .filter(|(_, note)| note.part == part_index)
            .map(|(index, note)| {
                let timing = performance.notes[index];
                (note.pitch, timing.onset, timing.onset + timing.duration)
            })
            .collect();
        assert_note_sets_match(
            &track.notes,
            &expected,
            tolerance,
            &format!("part {part_index} ({})", part.name),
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
    assert_part_tracks_match(&reconstructed.tracks, &score, &performance, tolerance);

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
    assert_part_tracks_match(&reconstructed.tracks, &score, &performance, tolerance);
}

#[test]
fn string_quartet_preserves_part_tracks_and_instrument_metadata() {
    let renderer = renderer();
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/string-quartet.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let bytes = write_midi_bytes(&score, &performance, MidiOptions::default()).unwrap();
    let (reconstructed, ppq) = reconstruct(&bytes);

    let expected: [(&str, &str, u8, u8); 4] = [
        ("Violin I", "Violin", 1, 41),
        ("Violin II", "Violin", 2, 41),
        ("Viola", "Viola", 3, 42),
        ("Violoncello", "Cello", 4, 43),
    ];
    assert_eq!(reconstructed.tracks.len(), expected.len());

    for (part_index, (track, (name, instrument, channel, program))) in
        reconstructed.tracks.iter().zip(expected).enumerate()
    {
        assert_eq!(track.name.as_deref(), Some(name), "part {part_index} name");
        assert_eq!(
            track.instrument_name.as_deref(),
            Some(instrument),
            "part {part_index} instrument"
        );
        assert_eq!(
            track.programs,
            vec![(0, channel - 1, program - 1)],
            "part {part_index} program"
        );
        assert!(!track.notes.is_empty(), "part {part_index} has no notes");
        assert!(
            track
                .note_channels
                .iter()
                .all(|&note_channel| note_channel == channel - 1),
            "part {part_index} used a channel other than {channel}"
        );
    }

    let max_mpq = reconstructed
        .tempo_events
        .iter()
        .map(|&(_, mpq)| mpq)
        .max()
        .unwrap();
    let tolerance = 0.5 * max_mpq as f64 / (ppq as f64 * 1_000_000.0) + 1e-6;
    assert_notes_match(&reconstructed.notes, &score, &performance, tolerance);
    assert_part_tracks_match(&reconstructed.tracks, &score, &performance, tolerance);
}

#[test]
fn same_pitch_overlaps_are_isolated_to_their_part_tracks() {
    let renderer = renderer();
    let mut score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/string-quartet.musicxml"
    ))
    .unwrap();
    let performance = renderer.predict_score(&score).unwrap();

    // Make every part play the same pitch at overlapping times. Cleanup must
    // happen within each track rather than shortening notes across parts.
    for note in &mut score.notes {
        note.pitch = 60;
    }

    let bytes = write_midi_bytes(&score, &performance, MidiOptions::default()).unwrap();
    let (reconstructed, _) = reconstruct(&bytes);
    assert_eq!(reconstructed.tracks.len(), score.parts.len());
    for (part_index, track) in reconstructed.tracks.iter().enumerate() {
        assert!(!track.notes.is_empty(), "part {part_index} has no notes");
        assert!(
            track
                .notes
                .iter()
                .all(|&(_, onset, offset)| offset - onset > 0.1),
            "part {part_index} had a note shortened by another part"
        );
    }
}

#[test]
fn default_options_are_tempo_map_480_ppq_velocity_55() {
    let options = MidiOptions::default();
    assert_eq!(options.mode, MidiTempoMode::TempoMap);
    assert_eq!(options.ppq, 480);
    assert_eq!(options.velocity, 55);
}
