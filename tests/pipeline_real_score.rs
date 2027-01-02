use std::path::Path;

use midly::{MetaMessage, Smf, TrackEventKind};
use rubato_generator::{MidiOptions, RenderSession, Score, TempoRenderer, TrackId};

fn renderer() -> TempoRenderer {
    TempoRenderer::from_files(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model_config.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/model.safetensors"),
    )
    .unwrap()
}

#[test]
fn real_string_orchestra_score_renders_with_part_staff_metadata() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../initial-poc/test-input/String Orchestra 15e.musicxml");
    if !path.exists() {
        eprintln!(
            "skipping real-score test; external fixture not present at {}",
            path.display()
        );
        return;
    }

    let score = Score::load_musicxml(&path).unwrap();
    let session = RenderSession::from_score(&renderer(), score, MidiOptions::default()).unwrap();

    assert_eq!(session.measure_count(), 132);
    assert_eq!(session.tracks().len(), 8);
    assert!(
        session.notes().len() > 1000,
        "got {} notes",
        session.notes().len()
    );

    let expected_ids = [
        TrackId {
            part_index: 0,
            staff: 1,
        },
        TrackId {
            part_index: 1,
            staff: 1,
        },
        TrackId {
            part_index: 1,
            staff: 2,
        },
        TrackId {
            part_index: 2,
            staff: 1,
        },
        TrackId {
            part_index: 3,
            staff: 1,
        },
        TrackId {
            part_index: 3,
            staff: 2,
        },
        TrackId {
            part_index: 4,
            staff: 1,
        },
        TrackId {
            part_index: 4,
            staff: 2,
        },
    ];
    let actual_ids: Vec<TrackId> = session.tracks().iter().map(|track| track.id()).collect();
    assert_eq!(actual_ids, expected_ids);
    assert!(session
        .tracks()
        .iter()
        .all(|track| !track.name().is_empty()));
    assert!(session
        .notes()
        .iter()
        .all(|note| note.off_tick >= note.on_tick));

    let bytes = session.finish().unwrap();
    let smf = Smf::parse(&bytes).unwrap();
    assert_eq!(smf.tracks.len(), 9);
    let mut tempo_events = 0;
    for event in &smf.tracks[0] {
        if matches!(event.kind, TrackEventKind::Meta(MetaMessage::Tempo(_))) {
            tempo_events += 1;
        }
    }
    assert!(tempo_events >= 1);
    for track in smf.tracks.iter().skip(1) {
        assert!(track
            .iter()
            .any(|event| matches!(event.kind, TrackEventKind::Meta(MetaMessage::TrackName(_)))));
    }
}
