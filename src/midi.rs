//! MIDI output for tempo-only performances.
//!
//! The default [`MidiTempoMode::TempoMap`] mode writes section-average tempo
//! events so playback reproduces the model's note timing exactly. The
//! [`MidiTempoMode::BakedTiming`] mode keeps a fixed 120 BPM tempo and bakes
//! the model timing into the note tick grid.
//!
//! Output is format 1 with a conductor track followed by one track per source
//! MusicXML part. Parts with multiple staves are split into one track per
//! staff. Part/staff names, instruments, channels, and programs are retained
//! when the score supplies them.

use std::path::Path;

use midly::num::{u15, u24, u28, u4, u7};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

use crate::error::{Error, Result};
use crate::score::Score;
use crate::tempo::TempoPerformance;
use crate::tempo_map::TempoMap;

const DEFAULT_TEMPO_MPQ: u32 = 500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MidiTempoMode {
    BakedTiming,
    #[default]
    TempoMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MidiOptions {
    pub mode: MidiTempoMode,
    pub ppq: u16,
    pub velocity: u8,
}

impl Default for MidiOptions {
    fn default() -> Self {
        Self {
            mode: MidiTempoMode::TempoMap,
            ppq: 480,
            velocity: 55,
        }
    }
}

struct OutputTrack<'a> {
    part_index: usize,
    staff: u8,
    name: String,
    instrument_name: Option<&'a str>,
    midi_channel: Option<u8>,
    midi_program: Option<u8>,
}

fn output_tracks(score: &Score) -> Vec<OutputTrack<'_>> {
    let mut staves_by_part = vec![Vec::new(); score.parts.len()];
    for note in &score.notes {
        if let Some(staves) = staves_by_part.get_mut(note.part) {
            let staff = note.staff.unwrap_or(1);
            if !staves.contains(&staff) {
                staves.push(staff);
            }
        }
    }

    let mut tracks = Vec::new();
    for (part_index, part) in score.parts.iter().enumerate() {
        let staves = &mut staves_by_part[part_index];
        staves.sort_unstable();
        if staves.is_empty() {
            staves.push(1);
        }
        let multiple_staves = staves.len() > 1;
        for &staff in staves.iter() {
            tracks.push(OutputTrack {
                part_index,
                staff,
                name: if multiple_staves {
                    format!("{} (Staff {staff})", part.name)
                } else {
                    part.name.clone()
                },
                instrument_name: part.instrument_name.as_deref(),
                midi_channel: part.midi_channel,
                midi_program: part.midi_program,
            });
        }
    }
    tracks
}

/// Write a MIDI file to `path`.
pub fn write_midi(
    score: &Score,
    performance: &TempoPerformance,
    options: MidiOptions,
    path: impl AsRef<Path>,
) -> Result<()> {
    let bytes = write_midi_bytes(score, performance, options)?;
    let path = path.as_ref();
    std::fs::write(path, bytes).map_err(|source| Error::Read {
        path: path.to_path_buf(),
        source,
    })
}

/// Encode a performance as a format-1 MIDI file.
///
/// Track 0 is a conductor track with tempo and time-signature events. Each
/// following track corresponds to one source score part, split by staff when
/// the part contains multiple staves.
pub fn write_midi_bytes(
    score: &Score,
    performance: &TempoPerformance,
    options: MidiOptions,
) -> Result<Vec<u8>> {
    let tracks = output_tracks(score);
    let channels = midi_channels(&tracks);
    let mut conductor_events: Vec<AbsEvent<'_>> = Vec::new();
    let mut track_events: Vec<Vec<AbsEvent<'_>>> = Vec::with_capacity(tracks.len());

    for track in &tracks {
        let mut events = vec![AbsEvent::track_name(0, &track.name)];
        if let Some(instrument_name) = track.instrument_name {
            events.push(AbsEvent::instrument_name(0, instrument_name));
        }
        track_events.push(events);
    }
    for (track_index, track) in tracks.iter().enumerate() {
        if let Some(program) = track.midi_program.and_then(zero_based_program) {
            track_events[track_index].push(AbsEvent::program_change(
                0,
                channels[track_index],
                program,
            ));
        }
    }

    match options.mode {
        MidiTempoMode::TempoMap => {
            let tempo_map = TempoMap::new(score, performance, options.ppq);
            if tempo_map.sections.is_empty() {
                conductor_events.push(AbsEvent::tempo(0, DEFAULT_TEMPO_MPQ));
            } else {
                for section in &tempo_map.sections {
                    conductor_events.push(AbsEvent::tempo(
                        section.tick,
                        section.microseconds_per_quarter,
                    ));
                }
            }
            for signature in &score.time_signatures {
                let beat = score.beat_map.beat_at(signature.start);
                let seconds = performance.seconds_at_beat(beat);
                let tick = tempo_map.event_tick(signature.start, seconds);
                conductor_events.push(AbsEvent::time_signature(
                    tick,
                    signature.beats,
                    signature.beat_type,
                ));
            }
            for (track_index, events) in track_events.iter_mut().enumerate() {
                append_note_events(
                    events,
                    score,
                    performance,
                    &tracks[track_index],
                    channels[track_index],
                    options,
                    |_, quarter, seconds| tempo_map.event_tick(quarter, seconds),
                );
            }
        }
        MidiTempoMode::BakedTiming => {
            conductor_events.push(AbsEvent::tempo(0, DEFAULT_TEMPO_MPQ));
            for signature in &score.time_signatures {
                let beat = score.beat_map.beat_at(signature.start);
                let seconds = performance.seconds_at_beat(beat);
                conductor_events.push(AbsEvent::time_signature(
                    baked_tick(seconds, options.ppq),
                    signature.beats,
                    signature.beat_type,
                ));
            }
            for (track_index, events) in track_events.iter_mut().enumerate() {
                append_note_events(
                    events,
                    score,
                    performance,
                    &tracks[track_index],
                    channels[track_index],
                    options,
                    |_, _, seconds| baked_tick(seconds, options.ppq),
                );
            }
        }
    }

    let mut smf = Smf::new(Header {
        format: Format::Parallel,
        timing: Timing::Metrical(u15::from_int_lossy(options.ppq)),
    });
    smf.tracks.push(build_track(conductor_events)?);
    for events in track_events {
        smf.tracks.push(build_track(events)?);
    }

    let mut bytes = Vec::new();
    smf.write_std(&mut bytes)
        .map_err(|error| Error::Midi(error.to_string()))?;
    Ok(bytes)
}

fn append_note_events<'a>(
    events: &mut Vec<AbsEvent<'a>>,
    score: &Score,
    performance: &TempoPerformance,
    track: &OutputTrack<'_>,
    channel: u8,
    options: MidiOptions,
    tick_for: impl Fn(usize, f64, f64) -> u64,
) {
    let mut intervals: Vec<NoteInterval> = score
        .notes
        .iter()
        .enumerate()
        .filter(|(_, note)| note.part == track.part_index && note.staff.unwrap_or(1) == track.staff)
        .map(|(index, note)| {
            let timing = performance.notes[index];
            let on = tick_for(index, note.start, timing.onset);
            let off = tick_for(
                index,
                note.start + note.duration,
                timing.onset + timing.duration,
            )
            .max(on);
            NoteInterval {
                pitch: note.pitch,
                on,
                off,
            }
        })
        .collect();

    sanitize_same_pitch_overlaps(&mut intervals);

    for interval in intervals {
        let key = u7::from_int_lossy(interval.pitch);
        let velocity = u7::from_int_lossy(options.velocity);
        let channel = u4::from_int_lossy(channel);
        events.push(AbsEvent {
            tick: interval.off,
            order: 2,
            kind: TrackEventKind::Midi {
                channel,
                message: MidiMessage::NoteOff { key, vel: 0.into() },
            },
        });
        events.push(AbsEvent {
            tick: interval.on,
            order: 3,
            kind: TrackEventKind::Midi {
                channel,
                message: MidiMessage::NoteOn { key, vel: velocity },
            },
        });
    }
}

fn midi_channels(tracks: &[OutputTrack<'_>]) -> Vec<u8> {
    let mut channels: Vec<Option<u8>> = vec![None; tracks.len()];
    let mut used = [false; 16];

    // Honor source channels when they are unique. Multiple staves from one
    // MusicXML part often share a part-level channel, so later duplicates are
    // assigned a free channel to keep the output tracks independent.
    for (index, track) in tracks.iter().enumerate() {
        if let Some(channel) = track.midi_channel.and_then(zero_based_channel) {
            if !used[channel as usize] {
                channels[index] = Some(channel);
                used[channel as usize] = true;
            }
        }
    }

    let mut available: Vec<u8> = (0..16).filter(|channel| !used[*channel as usize]).collect();
    for (index, channel) in channels.iter_mut().enumerate() {
        if channel.is_none() {
            *channel = Some(if available.is_empty() {
                (index % 16) as u8
            } else {
                available.remove(0)
            });
        }
    }

    channels
        .into_iter()
        .map(|channel| channel.unwrap_or(0))
        .collect()
}

fn zero_based_channel(channel: u8) -> Option<u8> {
    (1..=16).contains(&channel).then_some(channel - 1)
}

fn zero_based_program(program: u8) -> Option<u8> {
    (1..=128).contains(&program).then_some(program - 1)
}

#[derive(Debug, Clone, Copy)]
struct NoteInterval {
    pitch: u8,
    on: u64,
    off: u64,
}

/// Shorten earlier same-pitch notes so their note-offs never overlap the next
/// note-on. The returned intervals retain their original order.
fn sanitize_same_pitch_overlaps(intervals: &mut [NoteInterval]) {
    let mut indices: Vec<usize> = (0..intervals.len()).collect();
    indices.sort_by_key(|&index| (intervals[index].pitch, intervals[index].on));

    let mut index = 0;
    while index < indices.len() {
        let pitch = intervals[indices[index]].pitch;
        let mut group_end = index + 1;
        while group_end < indices.len() && intervals[indices[group_end]].pitch == pitch {
            group_end += 1;
        }

        for pair in indices[index..group_end].windows(2) {
            let current = pair[0];
            let next = pair[1];
            let next_on = intervals[next].on;
            if intervals[current].off > next_on {
                intervals[current].off = next_on.max(intervals[current].on);
            }
        }
        index = group_end;
    }
}

fn baked_tick(seconds: f64, ppq: u16) -> u64 {
    (seconds * ppq as f64 * 1_000_000.0 / DEFAULT_TEMPO_MPQ as f64)
        .round()
        .max(0.0) as u64
}

struct AbsEvent<'a> {
    tick: u64,
    /// Track metadata/tempo, time signature/program, note-off, note-on,
    /// end-of-track.
    order: u8,
    kind: TrackEventKind<'a>,
}

impl<'a> AbsEvent<'a> {
    fn tempo(tick: u64, mpq: u32) -> Self {
        Self {
            tick,
            order: 0,
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::from_int_lossy(mpq))),
        }
    }

    fn time_signature(tick: u64, beats: u32, beat_type: u32) -> Self {
        let denominator = if beat_type == 0 {
            0
        } else {
            beat_type.trailing_zeros() as u8
        };
        Self {
            tick,
            order: 1,
            kind: TrackEventKind::Meta(MetaMessage::TimeSignature(
                beats.min(u8::MAX as u32) as u8,
                denominator,
                24,
                8,
            )),
        }
    }

    fn track_name(tick: u64, name: &'a str) -> Self {
        Self {
            tick,
            order: 0,
            kind: TrackEventKind::Meta(MetaMessage::TrackName(name.as_bytes())),
        }
    }

    fn instrument_name(tick: u64, name: &'a str) -> Self {
        Self {
            tick,
            order: 0,
            kind: TrackEventKind::Meta(MetaMessage::InstrumentName(name.as_bytes())),
        }
    }

    fn program_change(tick: u64, channel: u8, program: u8) -> Self {
        Self {
            tick,
            order: 1,
            kind: TrackEventKind::Midi {
                channel: u4::from_int_lossy(channel),
                message: MidiMessage::ProgramChange {
                    program: u7::from_int_lossy(program),
                },
            },
        }
    }
}

fn build_track<'a>(mut events: Vec<AbsEvent<'a>>) -> Result<Vec<TrackEvent<'a>>> {
    let end_tick = events.iter().map(|event| event.tick).max().unwrap_or(0);
    events.push(AbsEvent {
        tick: end_tick,
        order: u8::MAX,
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    events.sort_by(|left, right| {
        left.tick
            .cmp(&right.tick)
            .then(left.order.cmp(&right.order))
    });

    let mut track = Vec::with_capacity(events.len());
    let mut previous = 0_u64;
    for event in events {
        let delta = event.tick.saturating_sub(previous);
        if delta > u28::max_value().as_int() as u64 {
            return Err(Error::Midi(format!(
                "event delta {delta} exceeds the MIDI 28-bit limit"
            )));
        }
        track.push(TrackEvent {
            delta: u28::from_int_lossy(delta as u32),
            kind: event.kind,
        });
        previous = event.tick;
    }
    Ok(track)
}
