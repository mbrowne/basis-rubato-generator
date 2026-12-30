//! Section-average tempo maps that preserve the model's audible timing.
//!
//! Score tempo markings are used only as section boundaries. Each section is
//! assigned the constant tempo whose playback duration equals the model's
//! elapsed seconds over that section, so notes keep their predicted timing
//! without double-counting tempo changes.

use crate::score::Score;
use crate::tempo::TempoPerformance;

/// One constant-tempo section of a score.
#[derive(Debug, Clone, PartialEq)]
pub struct TempoSection {
    pub start_quarter: f64,
    pub end_quarter: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start_seconds: f64,
    pub end_seconds: f64,
    /// Realized section-average tempo, clamped to MIDI's 24-bit range.
    pub microseconds_per_quarter: u32,
    /// Tick of the section's tempo meta event.
    pub tick: u64,
}

/// A tempo map built from score tempo-direction boundaries.
#[derive(Debug, Clone, PartialEq)]
pub struct TempoMap {
    pub ppq: u16,
    pub sections: Vec<TempoSection>,
}

impl TempoMap {
    /// Build a tempo map with one constant-tempo section per score tempo
    /// region.
    pub fn new(score: &Score, performance: &TempoPerformance, ppq: u16) -> Self {
        let mut boundaries = vec![0.0, score.end_quarter];
        boundaries.extend(
            score
                .tempo_directions
                .iter()
                .map(|direction| direction.start),
        );
        boundaries.retain(|quarter| *quarter >= 0.0 && *quarter <= score.end_quarter + 1e-9);
        boundaries
            .sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        boundaries.dedup_by(|left, right| (*left - *right).abs() < 1e-9);

        let mut sections = Vec::new();
        for window in boundaries.windows(2) {
            let start_quarter = window[0];
            let end_quarter = window[1];
            let quarter_span = end_quarter - start_quarter;
            if quarter_span <= 1e-9 {
                continue;
            }

            let start_beat = score.beat_map.beat_at(start_quarter);
            let end_beat = score.beat_map.beat_at(end_quarter);
            let start_seconds = performance.seconds_at_beat(start_beat);
            let end_seconds = performance.seconds_at_beat(end_beat);
            let raw_mpq = (end_seconds - start_seconds) / quarter_span * 1_000_000.0;
            let microseconds_per_quarter = raw_mpq.round().clamp(1.0, 0xFF_FFFF as f64) as u32;
            let tick = (start_quarter * ppq as f64).round().max(0.0) as u64;

            sections.push(TempoSection {
                start_quarter,
                end_quarter,
                start_beat,
                end_beat,
                start_seconds,
                end_seconds,
                microseconds_per_quarter,
                tick,
            });
        }

        Self { ppq, sections }
    }

    /// Index of the section that owns a score quarter position.
    pub fn section_index_at_quarter(&self, quarter: f64) -> Option<usize> {
        if self.sections.is_empty() {
            return None;
        }
        Some(
            self.sections
                .iter()
                .position(|section| quarter < section.end_quarter)
                .unwrap_or(self.sections.len() - 1),
        )
    }

    /// Convert a model-time event at a score quarter position to a MIDI tick.
    pub fn event_tick(&self, quarter: f64, seconds: f64) -> u64 {
        let Some(index) = self.section_index_at_quarter(quarter) else {
            return 0;
        };
        let section = &self.sections[index];
        let offset = (seconds - section.start_seconds) * self.ppq as f64 * 1_000_000.0
            / section.microseconds_per_quarter as f64;
        let tick = section.tick as f64 + offset.round();
        tick.max(section.tick as f64).max(0.0) as u64
    }

    /// Tick of the section's tempo meta event.
    pub fn section_tick(&self, section: &TempoSection) -> u64 {
        section.tick
    }
}
