//! Minimal MusicXML score IR and parser for tempo/feature extraction.
//!
//! The parser deliberately implements only the semantics used by the
//! basismixer render path: note timelines, ties, time signatures, directions,
//! slurs, and the configured articulations/fermatas.

use std::collections::HashMap;
use std::path::Path;

use musicxml::datatypes::{StartStop, StartStopContinue, Step, WedgeType};
use musicxml::elements::{
    ArticulationsType, AudibleType, DirectionTypeContents, DynamicsType, MeasureElement,
    MetronomeContents, NotationContentTypes, NoteType, PartElement, PartListElement, ScorePartwise,
    TimeBeatContents,
};
use musicxml::read_score_partwise;
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Source-part metadata needed to keep MusicXML parts distinct in output.
#[derive(Debug, Clone, Serialize)]
pub struct PartInfo {
    /// MusicXML `<part>` / `<score-part>` identifier.
    pub id: String,
    pub name: String,
    pub instrument_name: Option<String>,
    /// One-based MIDI channel from the source, when supplied.
    pub midi_channel: Option<u8>,
    /// One-based MIDI program from the source, when supplied.
    pub midi_program: Option<u8>,
}

/// A parsed score with a merged-part note list.
#[derive(Debug, Clone, Serialize)]
pub struct Score {
    pub notes: Vec<Note>,
    /// Source parts in score order. `Note::part` indexes into this vector.
    pub parts: Vec<PartInfo>,
    pub measures: Vec<Measure>,
    pub time_signatures: Vec<TimeSignature>,
    pub tempo_directions: Vec<TempoDirection>,
    pub loudness_directions: Vec<LoudnessDirection>,
    pub slurs: Vec<Slur>,
    /// Fermata positions in quarter notes. Only the first part contributes,
    /// matching `merge_parts`.
    pub fermatas: Vec<f64>,
    pub beat_map: BeatMap,
    pub end_quarter: f64,
    /// End of each part in quarter notes, before merging.
    pub part_ends: Vec<f64>,
}

/// A tie-resolved note. Onsets/durations are in quarter notes; the `onset_beats`
/// and `duration_beats` fields use the score's beat map.
#[derive(Debug, Clone, Serialize)]
pub struct Note {
    pub id: String,
    /// Index into `Score::parts` identifying the source MusicXML part.
    pub part: usize,
    pub pitch: u8,
    pub start: f64,
    pub duration: f64,
    pub onset_beats: f64,
    pub duration_beats: f64,
    pub voice: String,
    pub staff: Option<u8>,
    pub measure: usize,
    pub accent: bool,
    pub staccato: bool,
    pub fermata: bool,
    pub tie_resolved: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Measure {
    pub number: String,
    pub index: usize,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TimeSignature {
    pub start: f64,
    pub beats: u32,
    pub beat_type: u32,
    pub measure: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TempoDirectionKind {
    Constant,
    Increasing,
    Decreasing,
    Reset,
    Numeric,
}

#[derive(Debug, Clone, Serialize)]
pub struct TempoDirection {
    pub start: f64,
    /// End quarter, or `None` for an open-ended dynamic direction.
    pub end: Option<f64>,
    pub text: String,
    pub kind: TempoDirectionKind,
    pub bpm: Option<f64>,
    /// For `a tempo`-style directions, the constant tempo they refer back to.
    pub reference: Option<String>,
    pub part: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoudnessDirectionKind {
    Constant,
    Impulsive,
    Increasing,
    Decreasing,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoudnessDirection {
    pub start: f64,
    /// End quarter, or `None` for an open-ended dynamic direction.
    pub end: Option<f64>,
    pub text: String,
    pub kind: LoudnessDirectionKind,
    pub part: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Slur {
    pub start: f64,
    pub end: Option<f64>,
    pub part: usize,
}

/// Piecewise-linear map from quarter-note positions to time-signature beats.
#[derive(Debug, Clone, Serialize)]
pub struct BeatMap {
    keypoints: Vec<(f64, f64)>,
}

impl BeatMap {
    pub fn beat_at(&self, quarter: f64) -> f64 {
        if self.keypoints.is_empty() {
            return 0.0;
        }
        if self.keypoints.len() == 1 {
            return self.keypoints[0].1;
        }
        let first = self.keypoints[0];
        let second = self.keypoints[1];
        let last = self.keypoints[self.keypoints.len() - 1];
        let previous = self.keypoints[self.keypoints.len() - 2];
        if quarter <= first.0 {
            return first.1 + (quarter - first.0) * (second.1 - first.1) / (second.0 - first.0);
        }
        if quarter >= last.0 {
            return last.1 + (quarter - last.0) * (last.1 - previous.1) / (last.0 - previous.0);
        }
        let upper = self
            .keypoints
            .partition_point(|(x, _)| *x <= quarter)
            .max(1);
        let (x0, y0) = self.keypoints[upper - 1];
        let (x1, y1) = self.keypoints[upper];
        y0 + (quarter - x0) * (y1 - y0) / (x1 - x0)
    }

    pub fn keypoints(&self) -> &[(f64, f64)] {
        &self.keypoints
    }
}

impl Score {
    pub fn load_musicxml(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let parsed = read_score_partwise(path.to_string_lossy().as_ref())
            .map_err(|error| Error::ScoreParse(format!("{}: {error}", path.display())))?;
        Self::from_partwise(parsed)
    }

    pub fn from_partwise(score: musicxml::elements::ScorePartwise) -> Result<Self> {
        if score.content.part.is_empty() {
            return Err(Error::ScoreParse("score has no parts".to_string()));
        }

        let mut notes = Vec::new();
        let mut measures = Vec::new();
        let mut time_signatures = Vec::new();
        let mut tempo_directions = Vec::new();
        let mut loudness_directions = Vec::new();
        let mut slurs = Vec::new();
        let mut fermatas = Vec::new();
        let mut part_notes = Vec::new();
        let mut part_ends = Vec::new();
        let mut end_quarter = 0.0_f64;
        let mut part_info = part_info_by_id(&score);
        let mut parts = Vec::with_capacity(score.content.part.len());

        for (part_index, part) in score.content.part.iter().enumerate() {
            let part_id = part.attributes.id.0.clone();
            parts.push(part_info.remove(&part_id).unwrap_or_else(|| PartInfo {
                name: part_id.clone(),
                id: part_id,
                instrument_name: None,
                midi_channel: None,
                midi_program: None,
            }));

            let mut parser = PartParser {
                part_index,
                divisions: 1.0,
                cursor: 0.0,
                measure_index: 0,
                measure_start: 0.0,
                last_note_start: 0.0,
                notes: Vec::new(),
                measures: Vec::new(),
                time_signatures: Vec::new(),
                tempo_directions: Vec::new(),
                loudness_directions: Vec::new(),
                slurs: Vec::new(),
                fermatas: Vec::new(),
                tie_starts: Vec::new(),
                tie_stops: Vec::new(),
                open_slurs: HashMap::new(),
                pending_slurs: HashMap::new(),
                open_wedges: HashMap::new(),
                part_end: 0.0,
            };

            for element in &part.content {
                if let PartElement::Measure(measure) = element {
                    parser.parse_measure(measure)?;
                }
            }
            parser.finish_slurs();
            parser.finalize_ties();
            end_quarter = end_quarter.max(parser.cursor).max(parser.part_end);
            part_ends.push(parser.part_end.max(parser.cursor));
            part_notes.push(parser.notes);
            if part_index == 0 {
                measures = parser.measures;
                time_signatures = parser.time_signatures;
                fermatas = parser.fermatas;
            }
            tempo_directions.extend(parser.tempo_directions);
            loudness_directions.extend(parser.loudness_directions);
            slurs.extend(parser.slurs);
        }

        let mut voice_offsets = Vec::with_capacity(part_notes.len());
        let mut next_voice = 0_u32;
        for notes_in_part in &part_notes {
            voice_offsets.push(next_voice);
            let max_voice = notes_in_part
                .iter()
                .filter_map(|note| note.voice.parse::<u32>().ok())
                .max()
                .unwrap_or(0)
                .max(1);
            next_voice += max_voice;
        }
        for (part_index, mut notes_in_part) in part_notes.into_iter().enumerate() {
            for note in &mut notes_in_part {
                if let Ok(voice) = note.voice.parse::<u32>() {
                    note.voice = (voice + voice_offsets[part_index]).to_string();
                }
            }
            notes.extend(notes_in_part);
        }

        // Stable start sort matches the merged-part note ordering closely
        // enough for onset aggregation; equal onsets retain part order.
        notes.sort_by(|left, right| {
            left.start
                .partial_cmp(&right.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (index, note) in notes.iter_mut().enumerate() {
            note.id = format!("n{index}");
        }

        if measures.is_empty() {
            measures.push(Measure {
                number: "1".to_string(),
                index: 0,
                start: 0.0,
                end: end_quarter,
            });
        }
        if time_signatures.is_empty() {
            time_signatures.push(TimeSignature {
                start: 0.0,
                beats: 4,
                beat_type: 4,
                measure: 0,
            });
        }

        let beat_map = build_beat_map(&time_signatures, &measures, end_quarter);
        for note in &mut notes {
            note.onset_beats = beat_map.beat_at(note.start);
            note.duration_beats = beat_map.beat_at(note.start + note.duration) - note.onset_beats;
        }
        resolve_direction_ends(&mut tempo_directions, &mut loudness_directions, &part_ends);
        resolve_reset_references(&mut tempo_directions);

        Ok(Self {
            notes,
            parts,
            measures,
            time_signatures,
            tempo_directions,
            loudness_directions,
            slurs,
            fermatas,
            beat_map,
            end_quarter,
            part_ends,
        })
    }

    pub fn time_signature_at(&self, quarter: f64) -> TimeSignature {
        self.time_signatures
            .iter()
            .rev()
            .find(|signature| signature.start <= quarter + 1e-9)
            .copied()
            .unwrap_or(self.time_signatures[0])
    }

    pub fn measure_start_at(&self, quarter: f64) -> f64 {
        self.measures
            .iter()
            .rev()
            .find(|measure| measure.start <= quarter + 1e-9)
            .map_or(0.0, |measure| measure.start)
    }
}

fn part_info_by_id(score: &ScorePartwise) -> HashMap<String, PartInfo> {
    let mut parts = HashMap::new();
    for element in &score.content.part_list.content.content {
        let PartListElement::ScorePart(score_part) = element else {
            continue;
        };
        let score_instrument = score_part.content.score_instrument.first();
        let midi_instrument = score_instrument
            .and_then(|instrument| {
                score_part
                    .content
                    .midi_instrument
                    .iter()
                    .find(|midi| midi.attributes.id.0 == instrument.attributes.id.0)
            })
            .or_else(|| score_part.content.midi_instrument.first());
        let instrument_name = score_instrument
            .map(|instrument| instrument.content.instrument_name.content.clone())
            .or_else(|| {
                midi_instrument.and_then(|midi| {
                    midi.content
                        .midi_name
                        .as_ref()
                        .map(|name| name.content.clone())
                })
            });
        let id = score_part.attributes.id.0.clone();
        parts.insert(
            id.clone(),
            PartInfo {
                id,
                name: score_part.content.part_name.content.clone(),
                instrument_name,
                midi_channel: midi_instrument
                    .and_then(|midi| midi.content.midi_channel.as_ref())
                    .map(|channel| channel.content.0),
                midi_program: midi_instrument
                    .and_then(|midi| midi.content.midi_program.as_ref())
                    .map(|program| program.content.0),
            },
        );
    }
    parts
}

#[derive(Clone, Copy)]
enum SlurEventKind {
    Start,
    Stop,
    Continue,
}

#[derive(Clone, Copy)]
struct PendingSlur {
    end: f64,
    end_note_start: f64,
}

struct PartParser {
    part_index: usize,
    divisions: f64,
    cursor: f64,
    measure_index: usize,
    measure_start: f64,
    last_note_start: f64,
    notes: Vec<Note>,
    measures: Vec<Measure>,
    time_signatures: Vec<TimeSignature>,
    tempo_directions: Vec<TempoDirection>,
    loudness_directions: Vec<LoudnessDirection>,
    slurs: Vec<Slur>,
    fermatas: Vec<f64>,
    tie_starts: Vec<bool>,
    tie_stops: Vec<bool>,
    open_slurs: HashMap<u8, usize>,
    pending_slurs: HashMap<u8, PendingSlur>,
    open_wedges: HashMap<u8, usize>,
    part_end: f64,
}

impl PartParser {
    fn parse_measure(&mut self, measure: &musicxml::elements::Measure) -> Result<()> {
        self.measure_start = self.cursor;
        for element in &measure.content {
            match element {
                MeasureElement::Attributes(attributes) => {
                    if let Some(divisions) = &attributes.content.divisions {
                        self.divisions = divisions.content.0 as f64;
                    }
                    for time in &attributes.content.time {
                        if let Some(TimeBeatContents { beats, beat_type }) =
                            time.content.beats.first()
                        {
                            let beats = beats.content.parse::<u32>().unwrap_or(4);
                            let beat_type = beat_type.content.parse::<u32>().unwrap_or(4);
                            if self.part_index == 0 {
                                self.time_signatures.push(TimeSignature {
                                    start: self.cursor,
                                    beats,
                                    beat_type,
                                    measure: self.measure_index,
                                });
                            }
                        }
                    }
                }
                MeasureElement::Note(note) => self.parse_note(note)?,
                MeasureElement::Backup(backup) => {
                    self.cursor -= backup.content.duration.content.0 as f64 / self.divisions;
                }
                MeasureElement::Forward(forward) => {
                    self.cursor += forward.content.duration.content.0 as f64 / self.divisions;
                }
                MeasureElement::Direction(direction) => self.parse_direction(direction),
                _ => {}
            }
        }
        if self.part_index == 0 {
            self.measures.push(Measure {
                number: measure.attributes.number.0.clone(),
                index: self.measure_index,
                start: self.measure_start,
                end: self.cursor,
            });
        }
        self.measure_index += 1;
        self.part_end = self.part_end.max(self.cursor);
        Ok(())
    }

    fn parse_direction(&mut self, direction: &musicxml::elements::Direction) {
        let start = self.cursor;

        if let Some(sound) = &direction.content.sound {
            if let Some(tempo) = &sound.attributes.tempo {
                self.tempo_directions.push(TempoDirection {
                    start,
                    end: None,
                    text: format!("{}", tempo.0),
                    kind: TempoDirectionKind::Numeric,
                    bpm: Some(tempo.0),
                    reference: None,
                    part: self.part_index,
                });
            }
        }

        for direction_type in &direction.content.direction_type {
            match &direction_type.content {
                DirectionTypeContents::Words(words) => {
                    for word in words {
                        let text = word.content.trim();
                        if text.is_empty() {
                            continue;
                        }
                        if let Some(direction) = classify_words(text, start, self.part_index) {
                            match direction {
                                ClassifiedDirection::Tempo(mut tempo) => {
                                    tempo.part = self.part_index;
                                    self.tempo_directions.push(tempo);
                                }
                                ClassifiedDirection::Loudness(loudness) => {
                                    self.loudness_directions.push(loudness);
                                }
                            }
                        }
                    }
                }
                DirectionTypeContents::Dynamics(dynamics) => {
                    for dynamic in dynamics {
                        for dynamic_type in &dynamic.content {
                            if let Some((kind, normalized)) = dynamics_direction(dynamic_type) {
                                self.loudness_directions.push(LoudnessDirection {
                                    start,
                                    end: None,
                                    text: normalized.to_string(),
                                    kind,
                                    part: self.part_index,
                                });
                            }
                        }
                    }
                }
                DirectionTypeContents::Wedge(wedge) => {
                    let number = wedge
                        .attributes
                        .number
                        .as_ref()
                        .map_or(1, |number| number.0);
                    match wedge.attributes.r#type {
                        WedgeType::Crescendo => {
                            let index = self.loudness_directions.len();
                            self.loudness_directions.push(LoudnessDirection {
                                start,
                                end: None,
                                text: "crescendo".to_string(),
                                kind: LoudnessDirectionKind::Increasing,
                                part: self.part_index,
                            });
                            self.open_wedges.insert(number, index);
                        }
                        WedgeType::Diminuendo => {
                            let index = self.loudness_directions.len();
                            self.loudness_directions.push(LoudnessDirection {
                                start,
                                end: None,
                                text: "diminuendo".to_string(),
                                kind: LoudnessDirectionKind::Decreasing,
                                part: self.part_index,
                            });
                            self.open_wedges.insert(number, index);
                        }
                        WedgeType::Stop => {
                            if let Some(index) = self.open_wedges.remove(&number) {
                                self.loudness_directions[index].end = Some(self.cursor);
                            }
                        }
                        WedgeType::Continue => {}
                    }
                }
                DirectionTypeContents::Metronome(metronome) => {
                    if let Some(bpm) = metronome_bpm(metronome) {
                        self.tempo_directions.push(TempoDirection {
                            start,
                            end: None,
                            text: format!("{bpm}"),
                            kind: TempoDirectionKind::Numeric,
                            bpm: Some(bpm),
                            reference: None,
                            part: self.part_index,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    fn parse_note(&mut self, note: &musicxml::elements::Note) -> Result<()> {
        // Grace notes are removed by the normal render path and have no
        // duration; they do not advance the cursor.
        if matches!(note.content.info, NoteType::Grace(_)) {
            return Ok(());
        }

        let (chord, audible, duration, ties) = match &note.content.info {
            NoteType::Normal(info) => (
                info.chord.is_some(),
                &info.audible,
                info.duration.content.0 as f64 / self.divisions,
                info.tie.as_slice(),
            ),
            NoteType::Cue(info) => (
                info.chord.is_some(),
                &info.audible,
                info.duration.content.0 as f64 / self.divisions,
                &[][..],
            ),
            NoteType::Grace(_) => return Ok(()),
        };

        let start = if chord {
            self.last_note_start
        } else {
            self.cursor
        };
        let pitch = match audible {
            AudibleType::Pitch(pitch) => Some(pitch_to_midi(pitch)),
            AudibleType::Unpitched(_) => Some(0),
            AudibleType::Rest(_) => None,
        };

        if !chord {
            self.last_note_start = start;
        }

        let voice = note
            .content
            .voice
            .as_ref()
            .map(|voice| voice.content.clone())
            .filter(|voice| !voice.is_empty())
            .unwrap_or_else(|| "1".to_string());
        let staff = Some(
            note.content
                .staff
                .as_ref()
                .map_or(1, |staff| staff.content.0 as u8),
        );
        let mut has_fermata = false;
        let mut slur_events = Vec::new();
        for notations in &note.content.notations {
            for notation in &notations.content.notations {
                match notation {
                    NotationContentTypes::Slur(slur) => {
                        let number = slur
                            .attributes
                            .number
                            .as_ref()
                            .map(|number| number.0)
                            .unwrap_or_else(|| voice.parse::<u8>().unwrap_or(1));
                        slur_events.push((
                            number,
                            match slur.attributes.r#type {
                                StartStopContinue::Start => SlurEventKind::Start,
                                StartStopContinue::Stop => SlurEventKind::Stop,
                                StartStopContinue::Continue => SlurEventKind::Continue,
                            },
                        ));
                    }
                    NotationContentTypes::Fermata(_) => has_fermata = true,
                    _ => {}
                }
            }
        }

        if let Some(pitch) = pitch {
            let mut accent = false;
            let mut staccato = false;
            for notations in &note.content.notations {
                for notation in &notations.content.notations {
                    if let NotationContentTypes::Articulations(articulations) = notation {
                        for articulation in &articulations.content {
                            match articulation {
                                ArticulationsType::Accent(_) => accent = true,
                                ArticulationsType::Staccato(_) => staccato = true,
                                _ => {}
                            }
                        }
                    }
                }
            }

            let has_stop = ties
                .iter()
                .any(|tie| tie.attributes.r#type == StartStop::Stop);
            let has_start = ties
                .iter()
                .any(|tie| tie.attributes.r#type == StartStop::Start);

            self.insert_note(
                pitch,
                start,
                duration,
                voice,
                staff,
                accent,
                staccato,
                has_fermata,
                false,
            );
            self.tie_starts.push(has_start);
            self.tie_stops.push(has_stop);
        }

        if has_fermata && self.part_index == 0 {
            self.fermatas.push(start);
        }
        for (number, slur_type) in slur_events {
            match slur_type {
                SlurEventKind::Start => {
                    if let Some(pending) = self.pending_slurs.remove(&number) {
                        if pending.end_note_start < start {
                            let index = self.slurs.len();
                            self.slurs.push(Slur {
                                start,
                                end: None,
                                part: self.part_index,
                            });
                            self.open_slurs.insert(number, index);
                        } else {
                            self.slurs.push(Slur {
                                start,
                                end: Some(pending.end),
                                part: self.part_index,
                            });
                        }
                    } else {
                        let index = self.slurs.len();
                        self.slurs.push(Slur {
                            start,
                            end: None,
                            part: self.part_index,
                        });
                        self.open_slurs.insert(number, index);
                    }
                }
                SlurEventKind::Stop => {
                    if let Some(index) = self.open_slurs.remove(&number) {
                        self.slurs[index].end = Some(start + duration);
                    } else {
                        self.pending_slurs.insert(
                            number,
                            PendingSlur {
                                end: start + duration,
                                end_note_start: start,
                            },
                        );
                    }
                }
                SlurEventKind::Continue => {}
            }
        }

        if !chord {
            self.cursor += duration;
        }
        Ok(())
    }

    fn finish_slurs(&mut self) {
        let unfinished: std::collections::HashSet<usize> =
            self.open_slurs.values().copied().collect();
        if unfinished.is_empty() {
            return;
        }
        let mut index = 0;
        self.slurs.retain(|_| {
            let keep = !unfinished.contains(&index);
            index += 1;
            keep
        });
    }

    fn finalize_ties(&mut self) {
        let note_count = self.notes.len();
        let mut tie_prev = vec![None; note_count];
        let mut tie_next = vec![None; note_count];
        let mut ongoing: HashMap<(u8, Option<u8>, String), usize> = HashMap::new();

        for (index, (&stop, &start)) in self.tie_stops.iter().zip(&self.tie_starts).enumerate() {
            let note = &self.notes[index];
            let key = (note.pitch, note.staff, note.voice.clone());
            if stop {
                if let Some(previous) = ongoing.remove(&key) {
                    tie_prev[index] = Some(previous);
                    tie_next[previous] = Some(index);
                }
            }
            if start {
                ongoing.insert(key, index);
            }
        }

        let mut resolved = Vec::with_capacity(note_count);
        for (index, previous) in tie_prev.iter().enumerate() {
            if previous.is_some() {
                continue;
            }
            let mut note = self.notes[index].clone();
            let mut duration = 0.0;
            let mut fermata = false;
            let mut cursor = Some(index);
            while let Some(current) = cursor {
                duration += self.notes[current].duration;
                fermata |= self.notes[current].fermata;
                cursor = tie_next[current];
            }
            note.duration = duration;
            note.fermata = fermata;
            note.tie_resolved = tie_next[index].is_some();
            resolved.push(note);
        }
        self.notes = resolved;
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_note(
        &mut self,
        pitch: u8,
        start: f64,
        duration: f64,
        voice: String,
        staff: Option<u8>,
        accent: bool,
        staccato: bool,
        fermata: bool,
        tie_resolved: bool,
    ) {
        self.notes.push(Note {
            id: String::new(),
            part: self.part_index,
            pitch,
            start,
            duration,
            onset_beats: 0.0,
            duration_beats: 0.0,
            voice,
            staff,
            measure: self.measure_index,
            accent,
            staccato,
            fermata,
            tie_resolved,
        });
    }
}

enum ClassifiedDirection {
    Tempo(TempoDirection),
    Loudness(LoudnessDirection),
}

fn classify_words(text: &str, start: f64, part: usize) -> Option<ClassifiedDirection> {
    let normalized = normalize_words(text);
    if normalized.is_empty() {
        return None;
    }
    let compact = normalized.as_str();

    const TEMPO_CONSTANTS: &[&str] = &[
        "adagio",
        "agitato",
        "andante",
        "andantino",
        "animato",
        "appassionato",
        "arioso",
        "brillante",
        "cantabile",
        "comodo",
        "delicatissimo",
        "religioso",
        "dolente",
        "funebre",
        "grave",
        "grazioso",
        "langsamer",
        "larghetto",
        "largo",
        "leggiero",
        "leggierissimo",
        "lento",
        "lusingando",
        "maestoso",
        "mancando",
        "marcato",
        "mesto",
        "moderato",
        "mosso",
        "pesante",
        "piacevole",
        "prestissimo",
        "presto",
        "risoluto",
        "risvegliato",
        "scherzando",
        "secco",
        "semplice",
        "simplice",
        "slentando",
        "stretto",
        "stringendo",
        "teneramente",
        "tenuto",
        "tranquilamente",
        "tranquilo",
        "recitativo",
        "vivo",
        "vivacissimamente",
        "vivace",
        "allegro",
        "espressivo",
    ];
    const LOUDNESS_CONSTANTS: &[&str] = &[
        "dolcissimo",
        "dolce",
        "forte",
        "delicato",
        "energico",
        "piano",
        "pp",
        "p",
        "f",
        "sostenuto",
    ];

    if matches!(
        compact,
        "a tempo" | "in tempo" | "tempo i" | "tempo 1" | "tempo primo" | "doppio movimento"
    ) {
        return Some(ClassifiedDirection::Tempo(TempoDirection {
            start,
            end: None,
            text: compact.to_string(),
            kind: TempoDirectionKind::Reset,
            bpm: None,
            reference: None,
            part,
        }));
    }

    let content = strip_quantifiers(compact);

    if let Some(canonical) = match_dynamic_tempo(content) {
        return Some(ClassifiedDirection::Tempo(TempoDirection {
            start,
            end: None,
            text: canonical.to_string(),
            kind: if matches!(canonical, "accelerando" | "rubato") {
                TempoDirectionKind::Increasing
            } else {
                TempoDirectionKind::Decreasing
            },
            bpm: None,
            reference: None,
            part,
        }));
    }

    if let Some(canonical) = match_dynamic_loudness(content) {
        return Some(ClassifiedDirection::Loudness(LoudnessDirection {
            start,
            end: None,
            text: canonical.to_string(),
            kind: if canonical == "crescendo" {
                LoudnessDirectionKind::Increasing
            } else {
                LoudnessDirectionKind::Decreasing
            },
            part,
        }));
    }

    if TEMPO_CONSTANTS.contains(&content) {
        return Some(ClassifiedDirection::Tempo(TempoDirection {
            start,
            end: None,
            text: content.to_string(),
            kind: TempoDirectionKind::Constant,
            bpm: None,
            reference: None,
            part,
        }));
    }
    if LOUDNESS_CONSTANTS.contains(&content) {
        return Some(ClassifiedDirection::Loudness(LoudnessDirection {
            start,
            end: None,
            text: content.to_string(),
            kind: LoudnessDirectionKind::Constant,
            part,
        }));
    }
    None
}

fn normalize_words(text: &str) -> String {
    let lower = text
        .trim()
        .trim_matches(|character: char| !character.is_alphanumeric() && !character.is_whitespace())
        .to_lowercase();
    let tokens: Vec<String> = lower
        .split_whitespace()
        .map(|token| {
            let token = token.trim_matches(|character: char| !character.is_alphanumeric());
            let canonical = match token {
                "cresc" | "crescendo" => "crescendo",
                "decresc" | "decr" | "dimin" | "dim" | "decrescendo" | "diminuendo" => "diminuendo",
                "acceler" | "accel" | "acc" | "accelerando" => "accelerando",
                "ritenente" | "riten" | "ritenuto" => "ritenuto",
                "ritard" | "rit" | "ritardando" => "ritardando",
                "rallent" | "rall" | "rallentando" => "rallentando",
                "smorz" | "smorzando" => "smorzando",
                "dolciss" | "dolcissimo" => "dolcissimo",
                "sosten" | "sost" | "sostenuto" => "sostenuto",
                "allegretto" => "allegro",
                "espress" => "espressivo",
                other => other,
            };
            canonical.to_string()
        })
        .collect();
    tokens.join(" ")
}

fn strip_quantifiers(text: &str) -> &str {
    let mut rest = text;
    loop {
        let trimmed = rest
            .strip_prefix("poco a poco ")
            .or_else(|| rest.strip_prefix("poi a poi "))
            .or_else(|| rest.strip_prefix("molto "))
            .or_else(|| rest.strip_prefix("molta "))
            .or_else(|| rest.strip_prefix("poco "))
            .or_else(|| rest.strip_prefix("poca "))
            .or_else(|| rest.strip_prefix("piu "))
            .or_else(|| rest.strip_prefix("più "))
            .or_else(|| rest.strip_prefix("meno "))
            .or_else(|| rest.strip_prefix("sempre "))
            .or_else(|| rest.strip_prefix("troppo "))
            .or_else(|| rest.strip_prefix("quasi "))
            .or_else(|| rest.strip_prefix("assai "))
            .or_else(|| rest.strip_prefix("ben "))
            .or_else(|| rest.strip_prefix("gran "))
            .or_else(|| rest.strip_prefix("non troppo "))
            .or_else(|| rest.strip_prefix("ma non troppo "));
        match trimmed {
            Some(value) => rest = value,
            None => break,
        }
    }
    rest.split(" ma non troppo").next().unwrap_or(rest).trim()
}

fn match_dynamic_tempo(text: &str) -> Option<&'static str> {
    match text {
        "accelerando" | "rubato" => Some(if text == "rubato" {
            "rubato"
        } else {
            "accelerando"
        }),
        "ritardando" | "rallentando" | "ritenuto" => Some(match text {
            "ritardando" => "ritardando",
            "rallentando" => "rallentando",
            _ => "ritenuto",
        }),
        _ => None,
    }
}

fn match_dynamic_loudness(text: &str) -> Option<&'static str> {
    match text {
        "crescendo" => Some("crescendo"),
        "diminuendo" | "smorzando" | "raddolcendo" | "perdendosi" | "calando" => Some(match text {
            "diminuendo" => "diminuendo",
            "smorzando" => "smorzando",
            "raddolcendo" => "raddolcendo",
            "perdendosi" => "perdendosi",
            _ => "calando",
        }),
        _ => None,
    }
}

fn dynamics_direction(dynamics: &DynamicsType) -> Option<(LoudnessDirectionKind, &'static str)> {
    let (kind, text) = match dynamics {
        DynamicsType::P(_) => (LoudnessDirectionKind::Constant, "p"),
        DynamicsType::Pp(_) => (LoudnessDirectionKind::Constant, "pp"),
        DynamicsType::Ppp(_) => (LoudnessDirectionKind::Constant, "ppp"),
        DynamicsType::F(_) => (LoudnessDirectionKind::Constant, "f"),
        DynamicsType::Ff(_) => (LoudnessDirectionKind::Constant, "ff"),
        DynamicsType::Fff(_) => (LoudnessDirectionKind::Constant, "fff"),
        DynamicsType::Mp(_) => (LoudnessDirectionKind::Constant, "mp"),
        DynamicsType::Mf(_) => (LoudnessDirectionKind::Constant, "mf"),
        DynamicsType::Sf(_) => (LoudnessDirectionKind::Impulsive, "sf"),
        DynamicsType::Sfz(_) => (LoudnessDirectionKind::Impulsive, "sfz"),
        DynamicsType::Fp(_) => (LoudnessDirectionKind::Impulsive, "fp"),
        DynamicsType::Rfz(_) => (LoudnessDirectionKind::Impulsive, "rfz"),
        DynamicsType::OtherDynamics(other) => {
            let text = other.content.to_lowercase();
            return match text.as_str() {
                "n" => Some((LoudnessDirectionKind::Constant, "n")),
                "ffff" => Some((LoudnessDirectionKind::Constant, "ffff")),
                "fffff" => Some((LoudnessDirectionKind::Constant, "fffff")),
                "ffffff" => Some((LoudnessDirectionKind::Constant, "ffffff")),
                "pppp" => Some((LoudnessDirectionKind::Constant, "pppp")),
                "ppppp" => Some((LoudnessDirectionKind::Constant, "ppppp")),
                "pppppp" => Some((LoudnessDirectionKind::Constant, "pppppp")),
                "pf" => Some((LoudnessDirectionKind::Impulsive, "pf")),
                "rf" => Some((LoudnessDirectionKind::Impulsive, "rf")),
                "fz" => Some((LoudnessDirectionKind::Impulsive, "fz")),
                "sffz" => Some((LoudnessDirectionKind::Impulsive, "sffz")),
                "sfp" => Some((LoudnessDirectionKind::Impulsive, "sfp")),
                "sfzp" => Some((LoudnessDirectionKind::Impulsive, "sfzp")),
                "sfpp" => Some((LoudnessDirectionKind::Impulsive, "sfpp")),
                _ => None,
            };
        }
        _ => return None,
    };
    Some((kind, text))
}

fn metronome_bpm(metronome: &musicxml::elements::Metronome) -> Option<f64> {
    match &metronome.content {
        MetronomeContents::BeatBased(beat_based) => {
            let musicxml::elements::BeatEquation::BPM(per_minute) = &beat_based.equals else {
                return None;
            };
            let per_minute = per_minute.content.trim().parse::<f64>().ok()?;
            let unit_quarters = match beat_based.beat_unit.content {
                musicxml::datatypes::NoteTypeValue::Whole => 4.0,
                musicxml::datatypes::NoteTypeValue::Half => 2.0,
                musicxml::datatypes::NoteTypeValue::Quarter => 1.0,
                musicxml::datatypes::NoteTypeValue::Eighth => 0.5,
                musicxml::datatypes::NoteTypeValue::Sixteenth => 0.25,
                musicxml::datatypes::NoteTypeValue::ThirtySecond => 0.125,
                musicxml::datatypes::NoteTypeValue::SixtyFourth => 0.0625,
                _ => 1.0,
            };
            let dot_factor = match beat_based.beat_unit_dot.len() {
                0 => 1.0,
                1 => 1.5,
                _ => 1.75,
            };
            Some(per_minute * unit_quarters * dot_factor)
        }
        MetronomeContents::MetronomeBased(_) => None,
    }
}

fn pitch_to_midi(pitch: &musicxml::elements::Pitch) -> u8 {
    let step = match pitch.content.step.content {
        Step::C => 0,
        Step::D => 2,
        Step::E => 4,
        Step::F => 5,
        Step::G => 7,
        Step::A => 9,
        Step::B => 11,
    };
    let alter = pitch
        .content
        .alter
        .as_ref()
        .map_or(0, |alter| alter.content.0);
    let midi = (pitch.content.octave.content.0 as i16 + 1) * 12 + step + alter;
    midi.clamp(0, 127) as u8
}

fn resolve_direction_ends(
    tempo: &mut [TempoDirection],
    loudness: &mut [LoudnessDirection],
    part_ends: &[f64],
) {
    for (part, &part_end) in part_ends.iter().enumerate() {
        let mut tempo_indices: Vec<usize> = tempo
            .iter()
            .enumerate()
            .filter(|(_, direction)| {
                direction.part == part
                    && matches!(
                        direction.kind,
                        TempoDirectionKind::Constant | TempoDirectionKind::Reset
                    )
            })
            .map(|(index, _)| index)
            .collect();
        tempo_indices.sort_by(|&left, &right| {
            tempo[left]
                .start
                .partial_cmp(&tempo[right].start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        resolve_constant_group_ends(tempo, &tempo_indices, part_end, |direction| {
            &mut direction.end
        });

        let mut loudness_indices: Vec<usize> = loudness
            .iter()
            .enumerate()
            .filter(|(_, direction)| {
                direction.part == part && direction.kind == LoudnessDirectionKind::Constant
            })
            .map(|(index, _)| index)
            .collect();
        loudness_indices.sort_by(|&left, &right| {
            loudness[left]
                .start
                .partial_cmp(&loudness[right].start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        resolve_constant_group_ends(loudness, &loudness_indices, part_end, |direction| {
            &mut direction.end
        });
    }
}

/// Resolve the reference tempo of `a tempo` directions the same way as
/// `ResetTempoDirection.reference_tempo` (the earliest preceding constant
/// tempo in the merged timeline).
fn resolve_reset_references(tempo: &mut [TempoDirection]) {
    let constants: Vec<(f64, String)> = tempo
        .iter()
        .filter(|direction| direction.kind == TempoDirectionKind::Constant)
        .map(|direction| (direction.start, direction.text.clone()))
        .collect();
    for direction in tempo.iter_mut() {
        if direction.kind != TempoDirectionKind::Reset {
            continue;
        }
        direction.reference = constants
            .iter()
            .filter(|(start, _)| *start < direction.start - 1e-9)
            .min_by(|left, right| {
                left.0
                    .partial_cmp(&right.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(_, text)| text.clone());
    }
}

/// Match `partitura.score.set_end_times` for one constant-direction class.
fn resolve_constant_group_ends<T: DirectionStart>(
    directions: &mut [T],
    indices: &[usize],
    part_end: f64,
    end_of: impl Fn(&mut T) -> &mut Option<f64>,
) {
    let mut group_start = 0;
    while group_start < indices.len() {
        let start = directions[indices[group_start]].start_value();
        let mut group_end = group_start + 1;
        while group_end < indices.len()
            && (directions[indices[group_end]].start_value() - start).abs() < 1e-9
        {
            group_end += 1;
        }
        let next_start = indices
            .get(group_end)
            .map(|&index| directions[index].start_value());
        for &index in &indices[group_start..group_end] {
            let end = end_of(&mut directions[index]);
            if end.is_none() {
                *end = Some(next_start.unwrap_or(part_end));
            }
        }
        group_start = group_end;
    }
}

trait DirectionStart {
    fn start_value(&self) -> f64;
}

impl DirectionStart for TempoDirection {
    fn start_value(&self) -> f64 {
        self.start
    }
}

impl DirectionStart for LoudnessDirection {
    fn start_value(&self) -> f64 {
        self.start
    }
}

fn build_beat_map(
    time_signatures: &[TimeSignature],
    measures: &[Measure],
    end_quarter: f64,
) -> BeatMap {
    let mut times = vec![0.0, end_quarter];
    times.extend(time_signatures.iter().map(|signature| signature.start));
    times.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup_by(|left, right| (*left - *right).abs() < 1e-9);

    let mut keypoints: Vec<(f64, f64)> = Vec::new();
    let mut beat_value = 1.0;
    let mut signature_index = 0;
    let sorted_signatures = {
        let mut signatures = time_signatures.to_vec();
        signatures.sort_by(|left, right| {
            left.start
                .partial_cmp(&right.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        signatures
    };
    for time in times {
        while signature_index < sorted_signatures.len()
            && sorted_signatures[signature_index].start <= time + 1e-9
        {
            beat_value = sorted_signatures[signature_index].beat_type as f64 / 4.0;
            signature_index += 1;
        }
        keypoints.push((time, beat_value));
    }

    let mut beat_points = vec![(keypoints[0].0, 0.0)];
    for pair in keypoints.windows(2) {
        let (x0, beats_per_quarter) = pair[0];
        let (x1, _) = pair[1];
        let previous = beat_points.last().unwrap().1;
        beat_points.push((x1, previous + beats_per_quarter * (x1 - x0)));
    }

    if let Some(first_measure) = measures.first() {
        if let Some(signature) = time_signatures
            .iter()
            .find(|signature| (signature.start - first_measure.start).abs() < 1e-6)
        {
            let actual = interpolate(&beat_points, first_measure.end)
                - interpolate(&beat_points, first_measure.start);
            let normal = signature.beats as f64;
            if actual < normal {
                for (_, beat) in &mut beat_points {
                    *beat -= actual;
                }
            }
        }
    }

    BeatMap {
        keypoints: beat_points,
    }
}

fn interpolate(points: &[(f64, f64)], x: f64) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if points.len() == 1 {
        return points[0].1;
    }
    if x <= points[0].0 {
        let (x0, y0) = points[0];
        let (x1, y1) = points[1];
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        let (x0, y0) = points[last - 1];
        let (x1, y1) = points[last];
        return y1 + (x - x1) * (y1 - y0) / (x1 - x0);
    }
    let upper = points.partition_point(|(px, _)| *px <= x).max(1);
    let (x0, y0) = points[upper - 1];
    let (x1, y1) = points[upper];
    y0 + (x - x0) * (y1 - y0) / (x1 - x0)
}
