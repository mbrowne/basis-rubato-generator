#!/usr/bin/env python
"""Dump score/feature/tempo oracle data for the Rust parity tests.

Development-only tool. The Rust crate never needs Python; these JSON fixtures
are the reference outputs for parity tests.

Usage:
    PYTHONPATH=/path/to/basismixer python tools/dump_oracle.py \
        --model-dir /path/to/basismixer/asset \
        --score tests/fixtures/string-quartet.musicxml \
        --out tests/data/score_golden.json
"""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import partitura as pt
import partitura.score as score_mod
import torch
from partitura.utils.music import ensure_notearray
from basismixer.performance_codec import get_performance_codec
from basismixer.utils import (
    RENDER_CONFIG,
    get_unique_onset_idxs,
    post_process_predictions,
)
from bin.render_performance import compute_basis_from_score, load_model


def direction_dict(direction, quarter_map):
    kind = type(direction).__name__
    text = getattr(direction, "text", "") or ""
    end = getattr(direction, "end", None)
    result = {
        "kind": kind,
        "start": float(quarter_map(direction.start.t)),
        "end": None if end is None else float(quarter_map(end.t)),
        "text": text,
    }
    if isinstance(direction, score_mod.ResetTempoDirection):
        reference = direction.reference_tempo
        result["reference"] = None if reference is None else reference.text
    return result


def score_dict(part, basis, input_names, include_basis):
    measures = list(part.iter_all(score_mod.Measure))
    measure_starts = [float(measure.start.t) for measure in measures]
    notes = list(part.notes_tied)
    # partitura's quarter_map applies its anacrusis correction. Score note
    # positions in the Rust IR are unshifted quarter-note coordinates, with
    # the pickup correction confined to the beat map.
    quarter_origin = float(part.quarter_map(0))
    quarter_map = lambda t: float(part.quarter_map(t)) - quarter_origin
    beat_map = part.beat_map

    score_notes = []
    for note in notes:
        measure_index = max(0, bisect_right(measure_starts, note.start.t) - 1)
        start_quarter = float(quarter_map(note.start.t))
        end_quarter = float(quarter_map(note.start.t + note.duration_tied))
        score_notes.append(
            {
                "id": note.id,
                "pitch": int(note.midi_pitch),
                "start": start_quarter,
                "duration": end_quarter - start_quarter,
                "onset_beats": float(beat_map(note.start.t)),
                "duration_beats": float(
                    beat_map(note.start.t + note.duration_tied)
                    - beat_map(note.start.t)
                ),
                "voice": str(note.voice),
                "staff": int(note.staff),
                "measure": int(measure_index),
                "accent": "accent" in note.articulations,
                "staccato": "staccato" in note.articulations,
                "fermata": note.fermata is not None,
                "tie_resolved": note.tie_next is not None,
            }
        )

    result = {
        "score_notes": score_notes,
        "measures": [
            {
                "number": str(measure.number),
                "index": index,
                "start": float(quarter_map(measure.start.t)),
                "end": float(quarter_map(measure.end.t)),
            }
            for index, measure in enumerate(measures)
        ],
        "time_signatures": [
            {
                "start": float(quarter_map(ts.start.t)),
                "beats": int(ts.beats),
                "beat_type": int(ts.beat_type),
            }
            for ts in part.iter_all(score_mod.TimeSignature)
        ],
        "tempo_directions": [
            direction_dict(d, quarter_map)
            for d in part.iter_all(
                score_mod.TempoDirection, include_subclasses=True
            )
        ],
        "loudness_directions": [
            direction_dict(d, quarter_map)
            for d in part.iter_all(
                score_mod.LoudnessDirection, include_subclasses=True
            )
        ],
        "slurs": [
            {
                "start": float(quarter_map(slur.start.t)),
                "end": None
                if slur.end is None
                else float(quarter_map(slur.end.t)),
            }
            for slur in part.iter_all(score_mod.Slur)
        ],
        "fermatas": [
            float(quarter_map(fermata.start.t))
            for fermata in part.iter_all(score_mod.Fermata)
        ],
        "end_quarter": float(
            quarter_map(max((measure.end.t for measure in measures), default=0.0))
        ),
        "input_names": list(input_names),
    }

    if include_basis:
        onset_indices = get_unique_onset_idxs(
            np.asarray([note["onset_beats"] for note in score_notes])
        )
        basis32 = np.asarray(basis, dtype=np.float32)
        onset_basis = np.array(
            [np.mean(basis32[indices], axis=0) for indices in onset_indices],
            dtype=np.float32,
        )
        note_array = ensure_notearray(
            part,
            include_metrical_position=True,
            include_grace_notes=True,
            include_time_signature=True,
        )
        result["basis"] = basis32.tolist()
        result["basis_note_ids"] = note_array["id"].tolist()
        result["onset_basis"] = onset_basis.tolist()
        result["onset_indices"] = [indices.tolist() for indices in onset_indices]

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Directory containing config.json and model_params.pth",
    )
    parser.add_argument("--score", required=True, type=Path, help="MusicXML score")
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination JSON fixture",
    )
    parser.add_argument(
        "--no-basis",
        action="store_true",
        help="Omit notewise/onsetwise basis matrices (for large scores)",
    )
    args = parser.parse_args()

    config_path = args.model_dir / "config.json"
    params_path = args.model_dir / "model_params.pth"
    model, _ = load_model([(str(config_path), str(params_path))])
    basis, part = compute_basis_from_score(str(args.score), model.input_names)
    score_onsets = part.beat_map([note.start.t for note in part.notes_tied])

    predictions = model.predict(basis, score_onsets)
    post_process_predictions(predictions, RENDER_CONFIG)

    # Reproduce PerformanceCodec.decode's note ordering so the fixture can be
    # compared directly with the Rust tempo-only decode.
    note_info = np.array(
        [
            (
                note.midi_pitch,
                note.start.t,
                note.start.t + note.duration_tied,
            )
            for note in part.notes_tied
        ],
        dtype=[("pitch", "i4"), ("onset", "f4"), ("offset", "f4")],
    )
    sort_index = np.lexsort((note_info["pitch"], note_info["onset"]))
    beat_map = part.beat_map
    onsets = beat_map(note_info["onset"])[sort_index]
    durations = (
        beat_map(note_info["offset"]) - beat_map(note_info["onset"])
    )[sort_index]
    pitches = note_info["pitch"][sort_index]

    sorted_predictions = predictions[sort_index]
    onset_indices = get_unique_onset_idxs(onsets)
    onset_predictions = np.array(
        [
            np.mean(sorted_predictions["beat_period_standardized"][indices])
            for indices in onset_indices
        ]
    )

    performance = get_performance_codec(model.output_names).decode(
        part=part, parameters=predictions
    )
    expected_notes = [
        {
            "pitch": int(note["midi_pitch"]),
            "onset": float(note["note_on"]),
            "duration": float(note["note_off"] - note["note_on"]),
            "velocity": int(note["velocity"]),
        }
        for note in performance.notes
    ]

    golden = {
        "score": str(args.score),
        "beat_period_mean": 60.0 / 108.0,
        "beat_period_std": 0.1,
        "notes": [
            {"pitch": int(pitch), "onset": float(onset), "duration": float(duration)}
            for pitch, onset, duration in zip(pitches, onsets, durations)
        ],
        "onset_predictions": onset_predictions.tolist(),
        "expected_notes": expected_notes,
    }
    golden.update(
        score_dict(part, basis, model.input_names, include_basis=not args.no_basis)
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()