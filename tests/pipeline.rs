use midly::{MetaMessage, MidiMessage, Smf, TrackEventKind};
use rubato_generator::{
    write_midi_bytes, MetaEvent, MidiOptions, MidiTempoMode, NoteId, RenderSession, Score,
    TempoRenderer, TrackEvent, TrackId,
};

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn options(mode: MidiTempoMode) -> MidiOptions {
    MidiOptions {
        mode,
        ..MidiOptions::default()
    }
}

fn assert_identity_session_matches_writer(name: &str, mode: MidiTempoMode) {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture(name)).unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let expected = write_midi_bytes(&score, &performance, options(mode)).unwrap();

    let session = RenderSession::from_score(&renderer, score, options(mode)).unwrap();
    let actual = session.finish().unwrap();
    assert_eq!(actual, expected, "{name} {mode:?} identity parity");
}

fn assert_measure_identity_matches_writer(name: &str, mode: MidiTempoMode) {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture(name)).unwrap();
    let performance = renderer.predict_score(&score).unwrap();
    let expected = write_midi_bytes(&score, &performance, options(mode)).unwrap();

    let mut session = RenderSession::from_score(&renderer, score, options(mode)).unwrap();
    assert!(session.measure_count() > 0);
    for index in 0..session.measure_count() {
        let mut measure = session.measure_mut(index).unwrap();
        assert_eq!(measure.index(), index);
        assert_eq!(measure.info().index, index);
        for (_track, _event) in measure.events_mut() {}
    }
    assert!(session
        .measure_submissions()
        .iter()
        .all(|&count| count == 1));
    let actual = session.finish().unwrap();
    assert_eq!(actual, expected, "{name} {mode:?} measure identity parity");
}

#[test]
fn identity_session_matches_existing_writer_tempo_map() {
    assert_identity_session_matches_writer(
        "synthetic-directions.musicxml",
        MidiTempoMode::TempoMap,
    );
    assert_identity_session_matches_writer("string-quartet.musicxml", MidiTempoMode::TempoMap);
}

#[test]
fn identity_session_matches_existing_writer_baked_timing() {
    assert_identity_session_matches_writer(
        "synthetic-directions.musicxml",
        MidiTempoMode::BakedTiming,
    );
    assert_identity_session_matches_writer("string-quartet.musicxml", MidiTempoMode::BakedTiming);
}

#[test]
fn measure_identity_matches_existing_writer_both_modes() {
    assert_measure_identity_matches_writer(
        "synthetic-directions.musicxml",
        MidiTempoMode::TempoMap,
    );
    assert_measure_identity_matches_writer(
        "synthetic-directions.musicxml",
        MidiTempoMode::BakedTiming,
    );
    assert_measure_identity_matches_writer("string-quartet.musicxml", MidiTempoMode::TempoMap);
}

#[test]
fn session_exposes_stable_track_and_note_identity() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("synthetic-directions.musicxml")).unwrap();
    let session = RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();

    assert_eq!(session.tracks().len(), 2);
    assert_eq!(
        session.tracks()[0].id(),
        TrackId {
            part_index: 0,
            staff: 1
        }
    );
    assert_eq!(
        session.tracks()[1].id(),
        TrackId {
            part_index: 1,
            staff: 1
        }
    );
    assert_eq!(session.notes().len(), 13);
    for note in session.notes() {
        assert_eq!(session.note(note.id), Some(note));
        assert_eq!(note.track, session.tracks()[note.part_index].id());
        assert!(note.off_tick >= note.on_tick);
        assert_eq!(note.measure, session.score().notes[note.id.0].measure);
    }
}

#[test]
fn caller_added_cc_meta_and_velocity_survive_finish() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("synthetic-directions.musicxml")).unwrap();
    let mut session = RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();

    let track_id = session.tracks()[0].id();
    let track = session.track_mut(track_id).unwrap();
    let channel = track.channel();
    let mut first_note_on = None;
    for event in track.events_mut() {
        if let rubato_generator::EventKind::Midi {
            message: MidiMessage::NoteOn { vel, .. },
            ..
        } = &mut event.kind
        {
            *vel = midly::num::u7::from_int_lossy(99);
            if first_note_on.is_none() {
                first_note_on = Some(event.tick);
            }
        }
    }
    let note_on_tick = first_note_on.unwrap();
    track.push_event(TrackEvent::midi(
        note_on_tick,
        channel,
        MidiMessage::Controller {
            controller: midly::num::u7::from_int_lossy(1),
            value: midly::num::u7::from_int_lossy(64),
        },
    ));
    track.push_event(TrackEvent::meta(
        note_on_tick,
        MetaEvent::Marker(b"caller marker".to_vec()),
    ));

    let bytes = session.finish().unwrap();
    let smf = Smf::parse(&bytes).unwrap();
    let mut found_cc = false;
    let mut found_marker = false;
    let mut found_velocity = false;
    for event in &smf.tracks[1] {
        match &event.kind {
            TrackEventKind::Midi {
                message: MidiMessage::Controller { controller, value },
                ..
            } if controller.as_int() == 1 && value.as_int() == 64 => found_cc = true,
            TrackEventKind::Midi {
                message: MidiMessage::NoteOn { vel, .. },
                ..
            } if vel.as_int() == 99 => found_velocity = true,
            TrackEventKind::Meta(MetaMessage::Marker(text)) if text == b"caller marker" => {
                found_marker = true;
            }
            _ => {}
        }
    }
    assert!(found_cc, "caller CC1 survived");
    assert!(found_marker, "caller marker survived");
    assert!(found_velocity, "caller velocity survived");
}

#[test]
fn measure_coverage_errors_are_reported_by_finish() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("synthetic-directions.musicxml")).unwrap();

    let mut missing =
        RenderSession::from_score(&renderer, score.clone(), MidiOptions::default()).unwrap();
    missing.measure_mut(0).unwrap();
    let error = missing.finish().unwrap_err();
    assert!(error.to_string().contains("was not submitted"), "{error}");

    let mut duplicate =
        RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();
    for index in 0..duplicate.measure_count() {
        duplicate.measure_mut(index).unwrap();
    }
    duplicate.measure_mut(0).unwrap();
    let error = duplicate.finish().unwrap_err();
    assert!(error.to_string().contains("submitted 2 times"), "{error}");
}

#[test]
fn measure_views_expose_global_ticks_and_cross_bar_carry() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("synthetic-directions.musicxml")).unwrap();
    let mut session = RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();

    let mut all_carry_out = 0;
    let mut all_carry_in = 0;
    for index in 0..session.measure_count() {
        let measure = session.measure_mut(index).unwrap();
        let info = measure.info();
        assert!(info.end_tick >= info.start_tick);
        assert!(info.end_quarter >= info.start_quarter);
        assert_eq!(info.index, index);
        if index > 0 {
            let previous = measure.previous_measure().unwrap();
            assert_eq!(previous.index, index - 1);
        }
        all_carry_out += measure.carry_out().len();
        all_carry_in += measure.carry_in().len();
        for note in measure.notes() {
            assert_eq!(note.measure, index);
        }
    }
    assert!(all_carry_out > 0, "fixture should have a cross-bar note");
    assert!(all_carry_in > 0, "fixture should expose carry-in context");
}

#[test]
fn finish_rejects_invalid_event_references() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("synthetic-directions.musicxml")).unwrap();

    let mut bad_note =
        RenderSession::from_score(&renderer, score.clone(), MidiOptions::default()).unwrap();
    bad_note.tracks_mut()[0].events_mut()[0].source_note = Some(NoteId(9999));
    let error = bad_note.finish().unwrap_err();
    assert!(error.to_string().contains("missing source note"), "{error}");

    let mut bad_channel =
        RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();
    bad_channel.tracks_mut()[0].push_event(TrackEvent::midi(
        0,
        20,
        MidiMessage::Controller {
            controller: midly::num::u7::from_int_lossy(1),
            value: midly::num::u7::from_int_lossy(1),
        },
    ));
    let error = bad_channel.finish().unwrap_err();
    assert!(error.to_string().contains("MIDI channel 20"), "{error}");
}

#[test]
fn note_identity_points_at_source_note() {
    let renderer = renderer();
    let score = Score::load_musicxml(fixture("string-quartet.musicxml")).unwrap();
    let mut session = RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();

    let expected_note = NoteId(3);
    let mut found = false;
    for track in session.tracks_mut() {
        for event in track.events_mut() {
            if event.source_note == Some(expected_note) {
                found = true;
                assert!(matches!(
                    event.kind,
                    rubato_generator::EventKind::Midi { .. }
                ));
            }
        }
    }
    assert!(found, "source note should have generated events");
}

#[test]
fn note_info_matches_emitted_ticks_after_overlap_cleanup() {
    let renderer = renderer();
    for name in ["synthetic-directions.musicxml", "string-quartet.musicxml"] {
        let score = Score::load_musicxml(fixture(name)).unwrap();
        let session = RenderSession::from_score(&renderer, score, MidiOptions::default()).unwrap();
        for track in session.tracks() {
            for event in track.events() {
                let Some(note_id) = event.source_note else {
                    continue;
                };
                let info = session.note(note_id).unwrap();
                match event.kind {
                    rubato_generator::EventKind::Midi {
                        message: MidiMessage::NoteOn { .. },
                        ..
                    } => assert_eq!(event.tick, info.on_tick, "{name} {note_id}"),
                    rubato_generator::EventKind::Midi {
                        message: MidiMessage::NoteOff { .. },
                        ..
                    } => assert_eq!(event.tick, info.off_tick, "{name} {note_id}"),
                    _ => {}
                }
            }
        }
    }
}
