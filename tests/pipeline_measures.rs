use midly::{MidiMessage, Smf, TrackEventKind};
use rubato_generator::{
    conductor_tempo_events, conductor_time_signatures, write_midi_bytes, EventKind, MidiOptions,
    MidiTempoMode, RenderSession, Score, TempoRenderer, TrackEvent, TrackId,
};

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

fn parse(xml: &str) -> Score {
    Score::from_partwise(musicxml::parser::parse_from_xml_str(xml).unwrap()).unwrap()
}

const TWO_STAFF_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1">
      <part-name>Piano</part-name>
      <score-instrument id="P1-I1"><instrument-name>Piano</instrument-name></score-instrument>
      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>1</midi-program></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"#;

#[test]
fn multi_staff_parts_keep_stable_identity_and_channels() {
    let score = parse(TWO_STAFF_XML);
    let mut session =
        RenderSession::from_score(&renderer(), score, MidiOptions::default()).unwrap();

    let ids: Vec<TrackId> = session.tracks().iter().map(|track| track.id()).collect();
    assert_eq!(
        ids,
        vec![
            TrackId {
                part_index: 0,
                staff: 1
            },
            TrackId {
                part_index: 0,
                staff: 2
            }
        ]
    );
    assert_eq!(session.tracks()[0].name(), "Piano (Staff 1)");
    assert_eq!(session.tracks()[1].name(), "Piano (Staff 2)");
    assert_ne!(session.tracks()[0].channel(), session.tracks()[1].channel());
    assert!(session
        .notes()
        .iter()
        .all(|note| note.track == ids[note.staff as usize - 1]));

    // The whole-score mutation path addresses tracks by stable identity.
    for track in session.tracks_mut() {
        let target = if track.id().staff == 1 { 80 } else { 40 };
        for event in track.events_mut() {
            if let EventKind::Midi {
                message: MidiMessage::NoteOn { vel, .. },
                ..
            } = &mut event.kind
            {
                *vel = midly::num::u7::from_int_lossy(target);
            }
        }
    }
    let bytes = session.finish().unwrap();
    let smf = Smf::parse(&bytes).unwrap();
    let mut velocities = Vec::new();
    for track in smf.tracks.iter().skip(1) {
        for event in track {
            if let TrackEventKind::Midi {
                message: MidiMessage::NoteOn { vel, .. },
                ..
            } = event.kind
            {
                if vel.as_int() > 0 {
                    velocities.push(vel.as_int());
                }
            }
        }
    }
    velocities.sort_unstable();
    assert_eq!(velocities, vec![40, 80]);
}

#[test]
fn cross_measure_tie_is_one_logical_note_owned_by_its_source_measure() {
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let tied_index = score
        .notes
        .iter()
        .position(|note| note.tie_resolved)
        .expect("fixture should contain a resolved cross-measure tie");
    let tied_measure = score.notes[tied_index].measure;
    let tied_id = rubato_generator::NoteId(tied_index);

    let mut session =
        RenderSession::from_score(&renderer(), score, MidiOptions::default()).unwrap();
    let tied_info = session
        .notes()
        .iter()
        .find(|note| note.id == tied_id)
        .unwrap();
    assert!(tied_info.off_tick > tied_info.on_tick);
    assert!(tied_info.off_tick > session.measures()[tied_measure].end_tick);

    let mut note_ons = 0;
    let mut note_offs = 0;
    for track in session.tracks() {
        for event in track.events() {
            if event.source_note == Some(tied_id) {
                match event.kind {
                    EventKind::Midi {
                        message: MidiMessage::NoteOn { .. },
                        ..
                    } => note_ons += 1,
                    EventKind::Midi {
                        message: MidiMessage::NoteOff { .. },
                        ..
                    } => note_offs += 1,
                    _ => {}
                }
            }
        }
    }
    assert_eq!((note_ons, note_offs), (1, 1));

    // The source measure exposes both events; later measures do not.
    for index in 0..session.measure_count() {
        let mut view = session.measure_mut(index).unwrap();
        let owned: Vec<_> = view
            .events_mut()
            .filter(|(_, event)| event.source_note == Some(tied_id))
            .collect();
        if index == tied_measure {
            assert_eq!(owned.len(), 2, "tie should be owned by source measure");
        } else {
            assert!(owned.is_empty(), "measure {index} should not own the tie");
        }
    }
    session.finish().unwrap();
}

#[test]
fn measure_views_keep_global_tempo_and_time_signatures() {
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let performance = renderer().predict_score(&score).unwrap();
    let expected = write_midi_bytes(&score, &performance, MidiOptions::default()).unwrap();

    let mut session =
        RenderSession::from_score(&renderer(), score, MidiOptions::default()).unwrap();
    let tempo_events = conductor_tempo_events(&session);
    let time_signatures = conductor_time_signatures(&session);
    assert!(tempo_events.len() >= 2);
    assert!(time_signatures.len() >= 2);
    assert_eq!(time_signatures[0].1, 4);
    assert!(time_signatures.iter().any(|sig| sig.1 == 6));

    for index in 0..session.measure_count() {
        let mut view = session.measure_mut(index).unwrap();
        let info = view.info();
        assert!(info.start_tick <= info.end_tick);
        if index > 0 {
            assert!(info.start_tick >= view.previous_measure().unwrap().start_tick);
        }
        for (_track, _event) in view.events_mut() {}
    }
    assert_eq!(session.finish().unwrap(), expected);
}

#[test]
fn controller_state_carries_into_the_next_measure_view() {
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/synthetic-directions.musicxml"
    ))
    .unwrap();
    let mut session =
        RenderSession::from_score(&renderer(), score, MidiOptions::default()).unwrap();
    let track = session.tracks()[0].id();
    let channel = session.tracks()[0].channel();

    let first_start = session.measures()[0].start_tick;
    {
        let mut first = session.measure_mut(0).unwrap();
        first
            .push_event(
                track,
                TrackEvent::midi(
                    first_start,
                    channel,
                    MidiMessage::Controller {
                        controller: midly::num::u7::from_int_lossy(1),
                        value: midly::num::u7::from_int_lossy(73),
                    },
                ),
            )
            .unwrap();
    }

    let state = {
        let second = session.measure_mut(1).unwrap();
        second.controller_state_at_start()
    };
    assert!(state
        .iter()
        .any(|entry| { entry.track == track && entry.controller == 1 && entry.value == 73 }));

    for index in 2..session.measure_count() {
        session.measure_mut(index).unwrap();
    }
    let bytes = session.finish().unwrap();
    let smf = Smf::parse(&bytes).unwrap();
    let found = smf.tracks.iter().flatten().any(|event| {
        matches!(
            &event.kind,
            TrackEventKind::Midi {
                message: MidiMessage::Controller { controller, value },
                ..
            } if controller.as_int() == 1 && value.as_int() == 73
        )
    });
    assert!(found, "caller CC should be serialized");
}

#[test]
fn baked_measure_identity_matches_writer() {
    let score = Score::load_musicxml(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/string-quartet.musicxml"
    ))
    .unwrap();
    let options = MidiOptions {
        mode: MidiTempoMode::BakedTiming,
        ..MidiOptions::default()
    };
    let performance = renderer().predict_score(&score).unwrap();
    let expected = write_midi_bytes(&score, &performance, options).unwrap();
    let mut session = RenderSession::from_score(&renderer(), score, options).unwrap();
    for index in 0..session.measure_count() {
        let mut view = session.measure_mut(index).unwrap();
        for (_track, _event) in view.events_mut() {}
    }
    assert_eq!(session.finish().unwrap(), expected);
}
