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
//!
//! The module also exposes the owned, absolute-tick event representation used
//! by [`crate::pipeline::RenderSession`]. [`write_midi`] and
//! [`write_midi_bytes`] build the same event buffer as a session and run the
//! same finalizer, so the convenience API and the pipeline cannot diverge.

use std::fmt;
use std::path::Path;

use midly::num::{u15, u24, u28, u4, u7};
use midly::{
    Format, Header, MetaMessage, MidiMessage, Smf, SmpteTime, Timing,
    TrackEvent as MidlyTrackEvent, TrackEventKind,
};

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

/// Stable identity of an output track: the source MusicXML part index and
/// one-based staff number. Output track position is an implementation detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrackId {
    pub part_index: usize,
    pub staff: u8,
}

impl fmt::Display for TrackId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "part {} staff {}", self.part_index, self.staff)
    }
}

/// Stable identity of a note in [`Score::notes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NoteId(pub usize);

impl fmt::Display for NoteId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "note {}", self.0)
    }
}

/// An owned MIDI meta event. Byte payloads are owned so callers can add and
/// retain events without borrowing from a score or an intermediate SMF.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MetaEvent {
    TrackNumber(Option<u16>),
    Text(Vec<u8>),
    Copyright(Vec<u8>),
    TrackName(Vec<u8>),
    InstrumentName(Vec<u8>),
    Lyric(Vec<u8>),
    Marker(Vec<u8>),
    CuePoint(Vec<u8>),
    ProgramName(Vec<u8>),
    DeviceName(Vec<u8>),
    MidiChannel(u8),
    MidiPort(u8),
    EndOfTrack,
    Tempo(u32),
    SmpteOffset(SmpteTime),
    TimeSignature {
        numerator: u8,
        /// Base-2 exponent of the denominator (MIDI representation).
        denominator: u8,
        clocks_per_click: u8,
        thirty_seconds_per_quarter: u8,
    },
    KeySignature {
        fifths: i8,
        minor: bool,
    },
    SequencerSpecific(Vec<u8>),
    Unknown {
        meta_type: u8,
        data: Vec<u8>,
    },
}

impl MetaEvent {
    fn to_midly(&self) -> MetaMessage<'_> {
        match self {
            Self::TrackNumber(number) => MetaMessage::TrackNumber(*number),
            Self::Text(data) => MetaMessage::Text(data),
            Self::Copyright(data) => MetaMessage::Copyright(data),
            Self::TrackName(data) => MetaMessage::TrackName(data),
            Self::InstrumentName(data) => MetaMessage::InstrumentName(data),
            Self::Lyric(data) => MetaMessage::Lyric(data),
            Self::Marker(data) => MetaMessage::Marker(data),
            Self::CuePoint(data) => MetaMessage::CuePoint(data),
            Self::ProgramName(data) => MetaMessage::ProgramName(data),
            Self::DeviceName(data) => MetaMessage::DeviceName(data),
            Self::MidiChannel(channel) => MetaMessage::MidiChannel(u4::from_int_lossy(*channel)),
            Self::MidiPort(port) => MetaMessage::MidiPort(u7::from_int_lossy(*port)),
            Self::EndOfTrack => MetaMessage::EndOfTrack,
            Self::Tempo(mpq) => MetaMessage::Tempo(u24::from_int_lossy(*mpq)),
            Self::SmpteOffset(time) => MetaMessage::SmpteOffset(*time),
            Self::TimeSignature {
                numerator,
                denominator,
                clocks_per_click,
                thirty_seconds_per_quarter,
            } => MetaMessage::TimeSignature(
                *numerator,
                *denominator,
                *clocks_per_click,
                *thirty_seconds_per_quarter,
            ),
            Self::KeySignature { fifths, minor } => MetaMessage::KeySignature(*fifths, *minor),
            Self::SequencerSpecific(data) => MetaMessage::SequencerSpecific(data),
            Self::Unknown { meta_type, data } => MetaMessage::Unknown(*meta_type, data),
        }
    }

    /// Copy a borrowed midly meta message into the owned representation.
    pub fn from_midly(message: &MetaMessage<'_>) -> Self {
        match *message {
            MetaMessage::TrackNumber(number) => Self::TrackNumber(number),
            MetaMessage::Text(data) => Self::Text(data.to_vec()),
            MetaMessage::Copyright(data) => Self::Copyright(data.to_vec()),
            MetaMessage::TrackName(data) => Self::TrackName(data.to_vec()),
            MetaMessage::InstrumentName(data) => Self::InstrumentName(data.to_vec()),
            MetaMessage::Lyric(data) => Self::Lyric(data.to_vec()),
            MetaMessage::Marker(data) => Self::Marker(data.to_vec()),
            MetaMessage::CuePoint(data) => Self::CuePoint(data.to_vec()),
            MetaMessage::ProgramName(data) => Self::ProgramName(data.to_vec()),
            MetaMessage::DeviceName(data) => Self::DeviceName(data.to_vec()),
            MetaMessage::MidiChannel(channel) => Self::MidiChannel(channel.as_int()),
            MetaMessage::MidiPort(port) => Self::MidiPort(port.as_int()),
            MetaMessage::EndOfTrack => Self::EndOfTrack,
            MetaMessage::Tempo(mpq) => Self::Tempo(mpq.as_int()),
            MetaMessage::SmpteOffset(time) => Self::SmpteOffset(time),
            MetaMessage::TimeSignature(numerator, denominator, clocks, thirty_seconds) => {
                Self::TimeSignature {
                    numerator,
                    denominator,
                    clocks_per_click: clocks,
                    thirty_seconds_per_quarter: thirty_seconds,
                }
            }
            MetaMessage::KeySignature(fifths, minor) => Self::KeySignature { fifths, minor },
            MetaMessage::SequencerSpecific(data) => Self::SequencerSpecific(data.to_vec()),
            MetaMessage::Unknown(meta_type, data) => Self::Unknown {
                meta_type,
                data: data.to_vec(),
            },
        }
    }
}

/// The payload of an absolute-tick track event.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EventKind {
    Midi {
        /// Zero-based MIDI channel.
        channel: u8,
        message: MidiMessage,
    },
    SysEx(Vec<u8>),
    Escape(Vec<u8>),
    Meta(MetaEvent),
}

impl EventKind {
    /// Copy a borrowed midly event into the owned representation.
    pub fn from_midly(kind: &TrackEventKind<'_>) -> Self {
        match kind {
            TrackEventKind::Midi { channel, message } => Self::Midi {
                channel: channel.as_int(),
                message: *message,
            },
            TrackEventKind::SysEx(data) => Self::SysEx(data.to_vec()),
            TrackEventKind::Escape(data) => Self::Escape(data.to_vec()),
            TrackEventKind::Meta(message) => Self::Meta(MetaEvent::from_midly(message)),
        }
    }

    fn to_midly(&self) -> TrackEventKind<'_> {
        match self {
            Self::Midi { channel, message } => TrackEventKind::Midi {
                channel: u4::from_int_lossy(*channel),
                message: *message,
            },
            Self::SysEx(data) => TrackEventKind::SysEx(data),
            Self::Escape(data) => TrackEventKind::Escape(data),
            Self::Meta(meta) => TrackEventKind::Meta(meta.to_midly()),
        }
    }
}

/// Where an event came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventOrigin {
    /// Generated by rubato from the score or its fixed track layout.
    Session,
    /// Added or replaced by a caller.
    Caller,
}

/// An owned event at an absolute global MIDI tick.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TrackEvent {
    pub tick: u64,
    pub kind: EventKind,
    /// Source score note for note-on/note-off events generated by rubato.
    pub source_note: Option<NoteId>,
    pub origin: EventOrigin,
}

impl TrackEvent {
    /// Create a caller-owned event.
    pub fn new(tick: u64, kind: EventKind) -> Self {
        Self {
            tick,
            kind,
            source_note: None,
            origin: EventOrigin::Caller,
        }
    }

    /// Create a caller-owned MIDI channel event.
    pub fn midi(tick: u64, channel: u8, message: MidiMessage) -> Self {
        Self::new(tick, EventKind::Midi { channel, message })
    }

    /// Create a caller-owned meta event.
    pub fn meta(tick: u64, meta: MetaEvent) -> Self {
        Self::new(tick, EventKind::Meta(meta))
    }

    /// Attach source-note identity to a generated note event.
    pub fn with_source_note(mut self, note: NoteId) -> Self {
        self.source_note = Some(note);
        self
    }

    /// Stable ordering class used by the finalizer. Lower classes are written
    /// first when events share a tick.
    pub fn order(&self) -> u8 {
        event_order(&self.kind)
    }

    fn session(tick: u64, kind: EventKind) -> Self {
        Self {
            tick,
            kind,
            source_note: None,
            origin: EventOrigin::Session,
        }
    }
}

/// One output track with stable source identity and its mutable event buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderTrack {
    id: TrackId,
    name: String,
    instrument_name: Option<String>,
    channel: u8,
    program: Option<u8>,
    events: Vec<TrackEvent>,
}

impl RenderTrack {
    /// Stable `(part_index, staff)` identity.
    pub fn id(&self) -> TrackId {
        self.id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn instrument_name(&self) -> Option<&str> {
        self.instrument_name.as_deref()
    }

    /// Zero-based MIDI channel used by this track.
    pub fn channel(&self) -> u8 {
        self.channel
    }

    /// Zero-based MIDI program used by this track, when supplied by the score.
    pub fn program(&self) -> Option<u8> {
        self.program
    }

    pub fn events(&self) -> &[TrackEvent] {
        &self.events
    }

    pub fn events_mut(&mut self) -> &mut Vec<TrackEvent> {
        &mut self.events
    }

    pub fn push_event(&mut self, event: TrackEvent) {
        self.events.push(event);
    }
}

#[derive(Debug)]
pub(crate) struct EventBuffer {
    pub(crate) conductor: Vec<TrackEvent>,
    pub(crate) tracks: Vec<RenderTrack>,
}

#[derive(Debug, Clone)]
struct OutputTrack {
    id: TrackId,
    name: String,
    instrument_name: Option<String>,
    midi_channel: Option<u8>,
    midi_program: Option<u8>,
}

fn output_tracks(score: &Score) -> Vec<OutputTrack> {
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
                id: TrackId { part_index, staff },
                name: if multiple_staves {
                    format!("{} (Staff {staff})", part.name)
                } else {
                    part.name.clone()
                },
                instrument_name: part.instrument_name.clone(),
                midi_channel: part.midi_channel,
                midi_program: part.midi_program,
            });
        }
    }
    tracks
}

fn midi_channels(tracks: &[OutputTrack]) -> Vec<u8> {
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

fn track_layout(score: &Score) -> Vec<(OutputTrack, u8, Option<u8>)> {
    let tracks = output_tracks(score);
    let channels = midi_channels(&tracks);
    tracks
        .into_iter()
        .enumerate()
        .map(|(index, track)| {
            let program = track.midi_program.and_then(zero_based_program);
            (track, channels[index], program)
        })
        .collect()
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
    let buffer = build_event_buffer(score, performance, options, None);
    encode_event_buffer(buffer, options)
}

/// Build the canonical whole-score event buffer. Both [`write_midi_bytes`] and
/// [`crate::pipeline::RenderSession`] use this function.
pub(crate) fn build_event_buffer(
    score: &Score,
    performance: &TempoPerformance,
    options: MidiOptions,
    tempo_map: Option<&TempoMap>,
) -> EventBuffer {
    let layout = track_layout(score);
    let mut tracks: Vec<RenderTrack> = layout
        .iter()
        .map(|(track, channel, program)| RenderTrack {
            id: track.id,
            name: track.name.clone(),
            instrument_name: track.instrument_name.clone(),
            channel: *channel,
            program: *program,
            events: Vec::new(),
        })
        .collect();

    for (index, (track, _, program)) in layout.iter().enumerate() {
        let mut events = vec![TrackEvent::session(
            0,
            EventKind::Meta(MetaEvent::TrackName(track.name.as_bytes().to_vec())),
        )];
        if let Some(instrument_name) = &track.instrument_name {
            events.push(TrackEvent::session(
                0,
                EventKind::Meta(MetaEvent::InstrumentName(
                    instrument_name.as_bytes().to_vec(),
                )),
            ));
        }
        if let Some(program) = program {
            events.push(TrackEvent::session(
                0,
                EventKind::Midi {
                    channel: tracks[index].channel,
                    message: MidiMessage::ProgramChange {
                        program: u7::from_int_lossy(*program),
                    },
                },
            ));
        }
        tracks[index].events = events;
    }

    let mut conductor_events: Vec<TrackEvent> = Vec::new();
    let tick_ranges = note_tick_ranges(score, performance, options, tempo_map);

    match options.mode {
        MidiTempoMode::TempoMap => {
            let owned_tempo_map;
            let tempo_map = match tempo_map {
                Some(tempo_map) => tempo_map,
                None => {
                    owned_tempo_map = TempoMap::new(score, performance, options.ppq);
                    &owned_tempo_map
                }
            };
            if tempo_map.sections.is_empty() {
                conductor_events.push(TrackEvent::session(
                    0,
                    EventKind::Meta(MetaEvent::Tempo(DEFAULT_TEMPO_MPQ)),
                ));
            } else {
                for section in &tempo_map.sections {
                    conductor_events.push(TrackEvent::session(
                        section.tick,
                        EventKind::Meta(MetaEvent::Tempo(section.microseconds_per_quarter)),
                    ));
                }
            }
            for signature in &score.time_signatures {
                let beat = score.beat_map.beat_at(signature.start);
                let seconds = performance.seconds_at_beat(beat);
                let tick = tempo_map.event_tick(signature.start, seconds);
                conductor_events.push(time_signature_event(
                    tick,
                    signature.beats,
                    signature.beat_type,
                ));
            }
        }
        MidiTempoMode::BakedTiming => {
            conductor_events.push(TrackEvent::session(
                0,
                EventKind::Meta(MetaEvent::Tempo(DEFAULT_TEMPO_MPQ)),
            ));
            for signature in &score.time_signatures {
                let beat = score.beat_map.beat_at(signature.start);
                let seconds = performance.seconds_at_beat(beat);
                conductor_events.push(time_signature_event(
                    baked_tick(seconds, options.ppq),
                    signature.beats,
                    signature.beat_type,
                ));
            }
        }
    }

    for (track_index, (track, _, _)) in layout.iter().enumerate() {
        let channel = tracks[track_index].channel;
        append_note_events(
            &mut tracks[track_index].events,
            score,
            &tick_ranges,
            track,
            channel,
            options,
        );
    }

    EventBuffer {
        conductor: conductor_events,
        tracks,
    }
}

/// Compute each note's absolute on/off ticks in score order. This is the same
/// mapping used to build note events, exposed for measure metadata and
/// integrations that only need timing.
pub(crate) fn note_tick_ranges(
    score: &Score,
    performance: &TempoPerformance,
    options: MidiOptions,
    tempo_map: Option<&TempoMap>,
) -> Vec<(u64, u64)> {
    match options.mode {
        MidiTempoMode::TempoMap => {
            let owned_tempo_map;
            let tempo_map = match tempo_map {
                Some(tempo_map) => tempo_map,
                None => {
                    owned_tempo_map = TempoMap::new(score, performance, options.ppq);
                    &owned_tempo_map
                }
            };
            score
                .notes
                .iter()
                .enumerate()
                .map(|(index, note)| {
                    let timing = performance.notes[index];
                    let on = tempo_map.event_tick(note.start, timing.onset);
                    let off = tempo_map
                        .event_tick(note.start + note.duration, timing.onset + timing.duration)
                        .max(on);
                    (on, off)
                })
                .collect()
        }
        MidiTempoMode::BakedTiming => score
            .notes
            .iter()
            .enumerate()
            .map(|(index, _note)| {
                let timing = performance.notes[index];
                let on = baked_tick(timing.onset, options.ppq);
                let off = baked_tick(timing.onset + timing.duration, options.ppq).max(on);
                (on, off)
            })
            .collect(),
    }
}

fn time_signature_event(tick: u64, beats: u32, beat_type: u32) -> TrackEvent {
    let denominator = if beat_type == 0 {
        0
    } else {
        beat_type.trailing_zeros() as u8
    };
    TrackEvent::session(
        tick,
        EventKind::Meta(MetaEvent::TimeSignature {
            numerator: beats.min(u8::MAX as u32) as u8,
            denominator,
            clocks_per_click: 24,
            thirty_seconds_per_quarter: 8,
        }),
    )
}

fn append_note_events(
    events: &mut Vec<TrackEvent>,
    score: &Score,
    tick_ranges: &[(u64, u64)],
    track: &OutputTrack,
    track_channel: u8,
    options: MidiOptions,
) {
    let mut intervals: Vec<NoteInterval> = score
        .notes
        .iter()
        .enumerate()
        .filter(|(_, note)| {
            note.part == track.id.part_index && note.staff.unwrap_or(1) == track.id.staff
        })
        .map(|(index, note)| {
            let (on, off) = tick_ranges[index];
            NoteInterval {
                pitch: note.pitch,
                on,
                off,
                note_index: index,
            }
        })
        .collect();

    sanitize_same_pitch_overlaps(&mut intervals);

    for interval in intervals {
        let key = u7::from_int_lossy(interval.pitch);
        let velocity = u7::from_int_lossy(options.velocity);
        let channel = u4::from_int_lossy(track_channel);
        let note_id = NoteId(interval.note_index);
        events.push(TrackEvent {
            tick: interval.off,
            kind: EventKind::Midi {
                channel: channel.as_int(),
                message: MidiMessage::NoteOff { key, vel: 0.into() },
            },
            source_note: Some(note_id),
            origin: EventOrigin::Session,
        });
        events.push(TrackEvent {
            tick: interval.on,
            kind: EventKind::Midi {
                channel: channel.as_int(),
                message: MidiMessage::NoteOn { key, vel: velocity },
            },
            source_note: Some(note_id),
            origin: EventOrigin::Session,
        });
    }
}

pub(crate) fn baked_tick(seconds: f64, ppq: u16) -> u64 {
    (seconds * ppq as f64 * 1_000_000.0 / DEFAULT_TEMPO_MPQ as f64)
        .round()
        .max(0.0) as u64
}

#[derive(Debug, Clone, Copy)]
struct NoteInterval {
    pitch: u8,
    on: u64,
    off: u64,
    note_index: usize,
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

fn event_order(kind: &EventKind) -> u8 {
    match kind {
        EventKind::Meta(MetaEvent::EndOfTrack) => u8::MAX,
        EventKind::Meta(MetaEvent::Tempo(_))
        | EventKind::Meta(MetaEvent::TrackName(_))
        | EventKind::Meta(MetaEvent::InstrumentName(_))
        | EventKind::Meta(MetaEvent::Text(_))
        | EventKind::Meta(MetaEvent::Copyright(_))
        | EventKind::Meta(MetaEvent::Lyric(_))
        | EventKind::Meta(MetaEvent::Marker(_))
        | EventKind::Meta(MetaEvent::CuePoint(_))
        | EventKind::Meta(MetaEvent::ProgramName(_))
        | EventKind::Meta(MetaEvent::DeviceName(_))
        | EventKind::Meta(MetaEvent::TrackNumber(_))
        | EventKind::Meta(MetaEvent::SequencerSpecific(_))
        | EventKind::Meta(MetaEvent::Unknown { .. }) => 0,
        EventKind::Meta(MetaEvent::TimeSignature { .. })
        | EventKind::Meta(MetaEvent::KeySignature { .. })
        | EventKind::Meta(MetaEvent::SmpteOffset(_))
        | EventKind::Meta(MetaEvent::MidiChannel(_))
        | EventKind::Meta(MetaEvent::MidiPort(_))
        | EventKind::Midi {
            message: MidiMessage::ProgramChange { .. },
            ..
        }
        | EventKind::Midi {
            message: MidiMessage::Controller { .. },
            ..
        }
        | EventKind::Midi {
            message:
                MidiMessage::Aftertouch { .. }
                | MidiMessage::ChannelAftertouch { .. }
                | MidiMessage::PitchBend { .. },
            ..
        }
        | EventKind::SysEx(_)
        | EventKind::Escape(_) => 1,
        EventKind::Midi {
            message: MidiMessage::NoteOff { .. },
            ..
        } => 2,
        EventKind::Midi {
            message: MidiMessage::NoteOn { .. },
            ..
        } => 3,
    }
}

/// Serialize an owned event buffer as one format-1 SMF. This is the single
/// finalizer used by both the convenience writer and [`crate::RenderSession`].
pub(crate) fn encode_event_buffer(buffer: EventBuffer, options: MidiOptions) -> Result<Vec<u8>> {
    let mut smf = Smf::new(Header {
        format: Format::Parallel,
        timing: Timing::Metrical(u15::from_int_lossy(options.ppq)),
    });
    smf.tracks.push(build_track(&buffer.conductor)?);
    for track in &buffer.tracks {
        smf.tracks.push(build_track(&track.events)?);
    }

    let mut bytes = Vec::new();
    smf.write_std(&mut bytes)
        .map_err(|error| Error::Midi(error.to_string()))?;
    Ok(bytes)
}

fn build_track(events: &[TrackEvent]) -> Result<Vec<MidlyTrackEvent<'_>>> {
    let end_tick = events
        .iter()
        .filter(|event| !matches!(event.kind, EventKind::Meta(MetaEvent::EndOfTrack)))
        .map(|event| event.tick)
        .max()
        .unwrap_or(0);

    let mut ordered: Vec<&TrackEvent> = events
        .iter()
        .filter(|event| !matches!(event.kind, EventKind::Meta(MetaEvent::EndOfTrack)))
        .collect();
    // Stable sort: preserve insertion order within an ordering class.
    ordered.sort_by(|left, right| {
        left.tick
            .cmp(&right.tick)
            .then(left.order().cmp(&right.order()))
    });

    let mut track = Vec::with_capacity(ordered.len() + 1);
    let mut previous = 0_u64;
    for event in ordered {
        let delta = event.tick.saturating_sub(previous);
        if delta > u28::max_value().as_int() as u64 {
            return Err(Error::Midi(format!(
                "event delta {delta} exceeds the MIDI 28-bit limit"
            )));
        }
        track.push(MidlyTrackEvent {
            delta: u28::from_int_lossy(delta as u32),
            kind: event.kind.to_midly(),
        });
        previous = event.tick;
    }

    let delta = end_tick.saturating_sub(previous);
    if delta > u28::max_value().as_int() as u64 {
        return Err(Error::Midi(format!(
            "event delta {delta} exceeds the MIDI 28-bit limit"
        )));
    }
    track.push(MidlyTrackEvent {
        delta: u28::from_int_lossy(delta as u32),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    Ok(track)
}
