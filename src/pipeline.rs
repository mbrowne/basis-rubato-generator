//! Opt-in whole-score render sessions with optional measure-sized views.
//!
//! A [`RenderSession`] parses once, runs the tempo model once, and builds one
//! global [`TempoMap`] plus a caller-processable event buffer. Callers may
//! mutate the whole buffer through [`RenderSession::tracks_mut`], or process
//! one measure at a time through [`RenderSession::measure_mut`]. Both paths
//! finish through the same single-serialization finalizer used by
//! [`crate::write_midi_bytes`].
//!
//! Measure views are a granularity/composability option, not an inference
//! mode: every view is backed by the same full-score performance. The tempo
//! model is bidirectional, so independent per-measure inference would produce
//! different (and non-composable) results.
//!
//! # Whole-score fast path
//!
//! ```no_run
//! use rubato_generator::{MidiOptions, RenderSession, TempoRenderer};
//!
//! # fn main() -> rubato_generator::Result<()> {
//! let renderer = TempoRenderer::from_files(
//!     "assets/model_config.json",
//!     "assets/model.safetensors",
//! )?;
//! let mut session = RenderSession::from_musicxml(
//!     &renderer,
//!     "score.musicxml",
//!     MidiOptions::default(),
//! )?;
//!
//! // Process the complete event buffer in one pass.
//! for track in session.tracks_mut() {
//!     for event in track.events_mut() {
//!         // ... caller processing ...
//!         let _ = event;
//!     }
//! }
//!
//! let midi: Vec<u8> = session.finish()?;
//! # Ok(())
//! # }
//! ```
//!
//! # Measure-at-a-time path
//!
//! ```no_run
//! use rubato_generator::{MidiOptions, RenderSession, TempoRenderer};
//!
//! # fn main() -> rubato_generator::Result<()> {
//! let renderer = TempoRenderer::from_files(
//!     "assets/model_config.json",
//!     "assets/model.safetensors",
//! )?;
//! let score = rubato_generator::Score::load_musicxml("score.musicxml")?;
//! let mut session =
//!     RenderSession::from_score(&renderer, score, MidiOptions::default())?;
//!
//! for index in 0..session.measure_count() {
//!     let mut measure = session.measure_mut(index)?;
//!     for (track_id, event) in measure.events_mut() {
//!         // ... caller processing over global absolute ticks ...
//!         let _ = (track_id, event);
//!     }
//! }
//!
//! let midi: Vec<u8> = session.finish()?;
//! # Ok(())
//! # }
//! ```
//!
//! The score and inferred performance are immutable after construction.
//! Structural edits that would invalidate tempo inference require a new
//! session; only the event/timing representation is caller-mutable.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::midi::{
    baked_tick, build_event_buffer, encode_event_buffer, note_tick_ranges, EventBuffer, EventKind,
    EventOrigin, MetaEvent, MidiOptions, MidiTempoMode, NoteId, RenderTrack, TrackEvent, TrackId,
};
use crate::renderer::TempoRenderer;
use crate::score::{Note, Score};
use crate::tempo::TempoPerformance;
use crate::tempo_map::TempoMap;

/// Source identity and rendered timing for one score note.
#[derive(Debug, Clone, PartialEq)]
pub struct NoteInfo {
    /// Index into [`Score::notes`].
    pub id: NoteId,
    /// Output track that owns this note.
    pub track: TrackId,
    pub part_index: usize,
    /// One-based source staff.
    pub staff: u8,
    pub pitch: u8,
    /// Zero-based source measure index.
    pub measure: usize,
    pub start_quarter: f64,
    pub duration_quarters: f64,
    pub onset_seconds: f64,
    pub duration_seconds: f64,
    /// Absolute global MIDI tick of the note-on.
    pub on_tick: u64,
    /// Absolute global MIDI tick of the note-off.
    pub off_tick: u64,
}

/// Measure metadata on the score's common measure grid.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasureInfo {
    /// Zero-based measure index, matching [`crate::score::Measure::index`].
    pub index: usize,
    /// Display number from the MusicXML; not necessarily unique or numeric.
    pub number: String,
    pub start_quarter: f64,
    pub end_quarter: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start_seconds: f64,
    pub end_seconds: f64,
    /// Absolute global tick at the measure start. Ticks are never rebased.
    pub start_tick: u64,
    /// Absolute global tick at the measure end.
    pub end_tick: u64,
}

/// Last known value of a MIDI controller at a measure boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControllerValue {
    pub track: TrackId,
    /// Zero-based MIDI channel.
    pub channel: u8,
    pub controller: u8,
    pub value: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ControllerStamp {
    tick: u64,
    order: u8,
    position: usize,
    value: u8,
}

/// An immutable score plus one full-score inference and its rendered events.
///
/// Construction performs parsing (for [`Self::from_musicxml`]), basis
/// extraction, model inference, tempo decoding, tempo-map construction, and
/// event generation exactly once. Measure access never repeats inference.
#[derive(Debug)]
pub struct RenderSession {
    score: Score,
    performance: TempoPerformance,
    tempo_map: TempoMap,
    options: MidiOptions,
    conductor: Vec<TrackEvent>,
    tracks: Vec<RenderTrack>,
    notes: Vec<NoteInfo>,
    measures: Vec<MeasureInfo>,
    measure_submissions: Vec<usize>,
    measure_mode: bool,
}

impl RenderSession {
    /// Parse a MusicXML file and run one full-score inference.
    pub fn from_musicxml(
        renderer: &TempoRenderer,
        path: impl AsRef<Path>,
        options: MidiOptions,
    ) -> Result<Self> {
        let score = Score::load_musicxml(path)?;
        Self::from_score(renderer, score, options)
    }

    /// Run one full-score inference over an already parsed score.
    pub fn from_score(
        renderer: &TempoRenderer,
        score: Score,
        options: MidiOptions,
    ) -> Result<Self> {
        let performance = renderer.predict_score(&score)?;
        Ok(Self::from_performance(score, performance, options))
    }

    /// Build a session from an existing score and performance without
    /// repeating inference.
    pub fn from_performance(
        score: Score,
        performance: TempoPerformance,
        options: MidiOptions,
    ) -> Self {
        let tempo_map = TempoMap::new(&score, &performance, options.ppq);
        let buffer = build_event_buffer(&score, &performance, options, Some(&tempo_map));
        let measures = measure_infos(&score, &performance, &tempo_map, options);
        let notes = note_infos(&score, &performance, &tempo_map, options, &buffer.tracks);
        let measure_submissions = vec![0; measures.len()];
        Self {
            score,
            performance,
            tempo_map,
            options,
            conductor: buffer.conductor,
            tracks: buffer.tracks,
            notes,
            measures,
            measure_submissions,
            measure_mode: false,
        }
    }

    pub fn score(&self) -> &Score {
        &self.score
    }

    pub fn performance(&self) -> &TempoPerformance {
        &self.performance
    }

    pub fn tempo_map(&self) -> &TempoMap {
        &self.tempo_map
    }

    pub fn options(&self) -> MidiOptions {
        self.options
    }

    /// Tempo meta events owned by the session conductor track.
    pub fn tempo_events(&self) -> Vec<(u64, u32)> {
        conductor_tempo_events(self)
    }

    /// Time-signature meta events as
    /// `(tick, numerator, denominator_exponent)`.
    pub fn time_signature_events(&self) -> Vec<(u64, u8, u8)> {
        conductor_time_signatures(self)
    }

    /// Output tracks in canonical `(part, staff)` order.
    pub fn tracks(&self) -> &[RenderTrack] {
        &self.tracks
    }

    /// Mutable whole-score event buffer. The track layout itself is fixed.
    pub fn tracks_mut(&mut self) -> &mut [RenderTrack] {
        &mut self.tracks
    }

    pub fn track(&self, id: TrackId) -> Option<&RenderTrack> {
        self.tracks.iter().find(|track| track.id() == id)
    }

    pub fn track_mut(&mut self, id: TrackId) -> Option<&mut RenderTrack> {
        self.tracks.iter_mut().find(|track| track.id() == id)
    }

    /// Per-note source identity and rendered timing, in [`Score::notes`]
    /// order.
    pub fn notes(&self) -> &[NoteInfo] {
        &self.notes
    }

    pub fn note(&self, id: NoteId) -> Option<&NoteInfo> {
        self.notes.get(id.0)
    }

    pub fn measure_count(&self) -> usize {
        self.measures.len()
    }

    pub fn measures(&self) -> &[MeasureInfo] {
        &self.measures
    }

    pub fn measure_info(&self, index: usize) -> Option<&MeasureInfo> {
        self.measures.get(index)
    }

    /// Number of times each measure has been opened through
    /// [`Self::measure_mut`]. Nonzero only after measure processing begins.
    pub fn measure_submissions(&self) -> &[usize] {
        &self.measure_submissions
    }

    /// Open one measure for caller processing over the cached whole-score
    /// inference.
    ///
    /// Measure access is recorded. If any measure is opened, [`Self::finish`]
    /// requires every measure to have been opened exactly once. The returned
    /// view exposes only events owned by this measure; cross-bar notes remain
    /// single logical notes owned by their source measure.
    pub fn measure_mut(&mut self, index: usize) -> Result<MeasureView<'_>> {
        let Self {
            measures,
            tracks,
            notes,
            measure_submissions,
            measure_mode,
            ..
        } = self;
        let info = measures.get(index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "measure index {index} out of range for {} measures",
                measures.len()
            ))
        })?;
        *measure_mode = true;
        measure_submissions[index] += 1;
        Ok(MeasureView {
            info,
            measures,
            tracks,
            notes,
        })
    }

    /// Finalize the caller-mutated buffer into one format-1 MIDI byte vector.
    ///
    /// When measure processing was used, this validates that every measure
    /// was opened exactly once. The session's own conductor/tempo events are
    /// always retained; caller-added controllers, meta events, and velocity
    /// changes in the track buffers are preserved.
    pub fn finish(self) -> Result<Vec<u8>> {
        if self.measure_mode {
            for (index, &count) in self.measure_submissions.iter().enumerate() {
                if count == 0 {
                    return Err(Error::InvalidInput(format!(
                        "measure {index} was not submitted for processing"
                    )));
                }
                if count > 1 {
                    return Err(Error::InvalidInput(format!(
                        "measure {index} was submitted {count} times"
                    )));
                }
            }
        }
        let buffer = EventBuffer {
            conductor: self.conductor,
            tracks: self.tracks,
        };
        for track in &buffer.tracks {
            for event in track.events() {
                if let Some(note) = event.source_note {
                    if note.0 >= self.notes.len() {
                        return Err(Error::InvalidInput(format!(
                            "event references missing source note {note}"
                        )));
                    }
                }
                if let EventKind::Midi { channel, .. } = event.kind {
                    if channel > 15 {
                        return Err(Error::InvalidInput(format!(
                            "event uses MIDI channel {channel}, expected 0..=15"
                        )));
                    }
                }
            }
        }
        encode_event_buffer(buffer, self.options)
    }

    /// Finalize and write one format-1 MIDI file.
    pub fn finish_to_path(self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.finish()?;
        let path = path.as_ref();
        std::fs::write(path, bytes).map_err(|source| Error::Read {
            path: path.to_path_buf(),
            source,
        })
    }
}

/// A mutable window over one measure of a [`RenderSession`].
///
/// The view never rebases ticks, tempo, or note timing. Events owned by the
/// measure are:
///
/// - note events whose source note belongs to this measure (including a
///   cross-bar note's note-off, so the note is never emitted twice);
/// - caller-added non-note events whose absolute tick lies in
///   `[start_tick, end_tick)`.
///
/// Session-owned track metadata and conductor events are not mutable through
/// the view. Use [`Self::push_event`] to add an event to a track.
#[derive(Debug)]
pub struct MeasureView<'a> {
    info: &'a MeasureInfo,
    measures: &'a [MeasureInfo],
    tracks: &'a mut [RenderTrack],
    notes: &'a [NoteInfo],
}

impl<'a> MeasureView<'a> {
    pub fn info(&self) -> &MeasureInfo {
        self.info
    }

    pub fn index(&self) -> usize {
        self.info.index
    }

    pub fn next_measure(&self) -> Option<&MeasureInfo> {
        self.measures.get(self.info.index + 1)
    }

    /// Notes owned by the next measure, for lookahead-aware processors.
    /// These notes are context only; their events remain owned by the next
    /// measure.
    pub fn next_measure_notes(&self) -> Vec<&NoteInfo> {
        let Some(next) = self.next_measure() else {
            return Vec::new();
        };
        self.notes
            .iter()
            .filter(|note| note.measure == next.index)
            .collect()
    }

    pub fn previous_measure(&self) -> Option<&MeasureInfo> {
        self.info
            .index
            .checked_sub(1)
            .and_then(|i| self.measures.get(i))
    }

    /// Notes owned by this measure, including notes whose duration extends
    /// into a later measure.
    pub fn notes(&self) -> impl Iterator<Item = &NoteInfo> {
        let index = self.info.index;
        self.notes.iter().filter(move |note| note.measure == index)
    }

    /// Notes from earlier measures that are still sounding at this measure's
    /// start. They are context only; their events are owned by the earlier
    /// measure.
    pub fn carry_in(&self) -> Vec<&NoteInfo> {
        let index = self.info.index;
        let start = self.info.start_tick;
        self.notes
            .iter()
            .filter(|note| note.measure < index && note.on_tick < start && note.off_tick > start)
            .collect()
    }

    /// Notes owned by this measure that extend past its end tick.
    pub fn carry_out(&self) -> Vec<&NoteInfo> {
        let index = self.info.index;
        let end = self.info.end_tick;
        self.notes
            .iter()
            .filter(|note| note.measure == index && note.off_tick > end)
            .collect()
    }

    pub fn tracks(&self) -> impl Iterator<Item = &RenderTrack> {
        self.tracks.iter()
    }

    pub fn track(&self, id: TrackId) -> Option<&RenderTrack> {
        self.tracks.iter().find(|track| track.id() == id)
    }

    /// Mutable per-track windows over the events owned by this measure.
    pub fn tracks_mut(&mut self) -> impl Iterator<Item = MeasureTrackView<'_>> {
        let notes = self.notes;
        let index = self.info.index;
        let start = self.info.start_tick;
        let end = self.info.end_tick;
        self.tracks.iter_mut().map(move |track| {
            let id = track.id();
            MeasureTrackView {
                track_id: id,
                measure_index: index,
                start_tick: start,
                end_tick: end,
                notes,
                events: track.events_mut(),
            }
        })
    }

    pub fn track_mut(&mut self, id: TrackId) -> Option<MeasureTrackView<'_>> {
        let notes = self.notes;
        let index = self.info.index;
        let start = self.info.start_tick;
        let end = self.info.end_tick;
        let track = self.tracks.iter_mut().find(|track| track.id() == id)?;
        Some(MeasureTrackView {
            track_id: id,
            measure_index: index,
            start_tick: start,
            end_tick: end,
            notes,
            events: track.events_mut(),
        })
    }

    /// Iterate over every event owned by this measure, with its stable track
    /// identity.
    pub fn events_mut(&mut self) -> impl Iterator<Item = (TrackId, &mut TrackEvent)> {
        let notes = self.notes;
        let index = self.info.index;
        let start = self.info.start_tick;
        let end = self.info.end_tick;
        self.tracks.iter_mut().flat_map(move |track| {
            let id = track.id();
            track.events_mut().iter_mut().filter_map(move |event| {
                owns_event(event, notes, index, start, end).then_some((id, event))
            })
        })
    }

    /// Append a caller event to a track. The event keeps its absolute tick.
    pub fn push_event(&mut self, track: TrackId, event: TrackEvent) -> Result<()> {
        let target = self
            .tracks
            .iter_mut()
            .find(|candidate| candidate.id() == track)
            .ok_or_else(|| Error::InvalidInput(format!("unknown track {track}")))?;
        target.push_event(event);
        Ok(())
    }

    /// Controller state in effect at the measure start, derived from the
    /// current track buffers (including caller-added events).
    pub fn controller_state_at_start(&self) -> Vec<ControllerValue> {
        let start = self.info.start_tick;
        let mut latest: HashMap<(TrackId, u8, u8), ControllerStamp> = HashMap::new();
        for track in self.tracks.iter() {
            let track_id = track.id();
            for (position, event) in track.events().iter().enumerate() {
                if event.tick > start {
                    continue;
                }
                let EventKind::Midi {
                    channel,
                    message: midly::MidiMessage::Controller { controller, value },
                } = &event.kind
                else {
                    continue;
                };
                let candidate = ControllerStamp {
                    tick: event.tick,
                    order: event.order(),
                    position,
                    value: value.as_int(),
                };
                let key = (track_id, *channel, controller.as_int());
                let replace = latest.get(&key).is_none_or(|current| candidate > *current);
                if replace {
                    latest.insert(key, candidate);
                }
            }
        }
        let mut state: Vec<ControllerValue> = latest
            .into_iter()
            .map(|((track, channel, controller), stamp)| ControllerValue {
                track,
                channel,
                controller,
                value: stamp.value,
            })
            .collect();
        state.sort_by_key(|entry| (entry.track, entry.channel, entry.controller));
        state
    }
}

/// Mutable view of one track's measure-owned events.
#[derive(Debug)]
pub struct MeasureTrackView<'a> {
    track_id: TrackId,
    measure_index: usize,
    start_tick: u64,
    end_tick: u64,
    notes: &'a [NoteInfo],
    events: &'a mut Vec<TrackEvent>,
}

impl<'a> MeasureTrackView<'a> {
    pub fn id(&self) -> TrackId {
        self.track_id
    }

    pub fn measure_index(&self) -> usize {
        self.measure_index
    }

    pub fn events(&self) -> impl Iterator<Item = &TrackEvent> {
        let notes = self.notes;
        let index = self.measure_index;
        let start = self.start_tick;
        let end = self.end_tick;
        self.events
            .iter()
            .filter(move |event| owns_event(event, notes, index, start, end))
    }

    pub fn events_mut(&mut self) -> impl Iterator<Item = &mut TrackEvent> {
        let notes = self.notes;
        let index = self.measure_index;
        let start = self.start_tick;
        let end = self.end_tick;
        self.events
            .iter_mut()
            .filter(move |event| owns_event(event, notes, index, start, end))
    }

    /// Append a caller event to this track. It becomes measure-owned for
    /// subsequent views when its tick lies in this measure's range.
    pub fn push_event(&mut self, event: TrackEvent) {
        self.events.push(event);
    }
}

fn owns_event(
    event: &TrackEvent,
    notes: &[NoteInfo],
    measure_index: usize,
    start_tick: u64,
    end_tick: u64,
) -> bool {
    if let Some(note) = event.source_note {
        return notes
            .get(note.0)
            .is_some_and(|note| note.measure == measure_index);
    }
    event.origin == EventOrigin::Caller && event.tick >= start_tick && event.tick < end_tick
}

fn measure_infos(
    score: &Score,
    performance: &TempoPerformance,
    tempo_map: &TempoMap,
    options: MidiOptions,
) -> Vec<MeasureInfo> {
    score
        .measures
        .iter()
        .map(|measure| {
            let start_beat = score.beat_map.beat_at(measure.start);
            let end_beat = score.beat_map.beat_at(measure.end);
            let start_seconds = performance.seconds_at_beat(start_beat);
            let end_seconds = performance.seconds_at_beat(end_beat);
            let (start_tick, end_tick) = match options.mode {
                MidiTempoMode::TempoMap => (
                    tempo_map.event_tick(measure.start, start_seconds),
                    tempo_map.event_tick(measure.end, end_seconds),
                ),
                MidiTempoMode::BakedTiming => (
                    baked_tick(start_seconds, options.ppq),
                    baked_tick(end_seconds, options.ppq),
                ),
            };
            MeasureInfo {
                index: measure.index,
                number: measure.number.clone(),
                start_quarter: measure.start,
                end_quarter: measure.end,
                start_beat,
                end_beat,
                start_seconds,
                end_seconds,
                start_tick,
                end_tick,
            }
        })
        .collect()
}

fn note_infos(
    score: &Score,
    performance: &TempoPerformance,
    tempo_map: &TempoMap,
    options: MidiOptions,
    tracks: &[RenderTrack],
) -> Vec<NoteInfo> {
    let tick_ranges = note_tick_ranges(score, performance, options, Some(tempo_map));
    let track_ids: HashMap<(usize, u8), TrackId> = tracks
        .iter()
        .map(|track| {
            let id = track.id();
            ((id.part_index, id.staff), id)
        })
        .collect();

    let mut infos: Vec<NoteInfo> = score
        .notes
        .iter()
        .enumerate()
        .map(|(index, note)| {
            let staff = note.staff.unwrap_or(1);
            let track = track_ids
                .get(&(note.part, staff))
                .copied()
                .unwrap_or(TrackId {
                    part_index: note.part,
                    staff,
                });
            let timing = performance.notes[index];
            let (on_tick, off_tick) = tick_ranges[index];
            NoteInfo {
                id: NoteId(index),
                track,
                part_index: note.part,
                staff,
                pitch: note.pitch,
                measure: note_measure(score, note),
                start_quarter: note.start,
                duration_quarters: note.duration,
                onset_seconds: timing.onset,
                duration_seconds: timing.duration,
                on_tick,
                off_tick,
            }
        })
        .collect();

    // Match the builder's per-track same-pitch overlap cleanup so note
    // metadata describes the emitted note-off ticks.
    for track in tracks {
        let track_id = track.id();
        let mut indices: Vec<usize> = infos
            .iter()
            .enumerate()
            .filter(|(_, note)| note.track == track_id)
            .map(|(index, _)| index)
            .collect();
        indices.sort_by_key(|&index| (infos[index].pitch, infos[index].on_tick));

        let mut group_start = 0;
        while group_start < indices.len() {
            let pitch = infos[indices[group_start]].pitch;
            let mut group_end = group_start + 1;
            while group_end < indices.len() && infos[indices[group_end]].pitch == pitch {
                group_end += 1;
            }
            for pair in indices[group_start..group_end].windows(2) {
                let next_on = infos[pair[1]].on_tick;
                if infos[pair[0]].off_tick > next_on {
                    infos[pair[0]].off_tick = next_on.max(infos[pair[0]].on_tick);
                }
            }
            group_start = group_end;
        }
    }

    infos
}

fn note_measure(score: &Score, note: &Note) -> usize {
    if note.measure < score.measures.len() {
        return note.measure;
    }
    score
        .measures
        .iter()
        .position(|measure| note.start >= measure.start - 1e-9 && note.start < measure.end - 1e-9)
        .unwrap_or_else(|| score.measures.len().saturating_sub(1))
}

/// Convenience access to the conductor meta events owned by a session.
///
/// This is primarily useful for integrations that copy rubato's tempo map
/// into a caller-owned SMF; it is not needed for normal session use.
pub fn conductor_tempo_events(session: &RenderSession) -> Vec<(u64, u32)> {
    session
        .conductor
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Meta(MetaEvent::Tempo(mpq)) => Some((event.tick, *mpq)),
            _ => None,
        })
        .collect()
}

/// Convenience access to conductor time-signature events as
/// `(tick, numerator, denominator_exponent)`.
pub fn conductor_time_signatures(session: &RenderSession) -> Vec<(u64, u8, u8)> {
    session
        .conductor
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Meta(MetaEvent::TimeSignature {
                numerator,
                denominator,
                ..
            }) => Some((event.tick, *numerator, *denominator)),
            _ => None,
        })
        .collect()
}
