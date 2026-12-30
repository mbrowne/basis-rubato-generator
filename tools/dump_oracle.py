#!/usr/bin/env python
"""Dump score-level oracle data for the Rust tempo/score/feature tests.

Development-only tool. The Rust crate never needs Python; these JSON fixtures
are the reference outputs for parity tests.

Usage:
    PYTHONPATH=/path/to/basismixer python tools/dump_oracle.py \
        --model-dir /path/to/basismixer/asset \
        --score tests/fixtures/string-quartet.musicxml \
        --out tests/data/tempo_golden.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from basismixer.performance_codec import get_performance_codec
from basismixer.utils import (
    RENDER_CONFIG,
    get_unique_onset_idxs,
    post_process_predictions,
)
from bin.render_performance import compute_basis_from_score, load_model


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
        "input_names": model.input_names.tolist(),
        "beat_period_mean": 60.0 / 108.0,
        "beat_period_std": 0.1,
        "notes": [
            {"pitch": int(pitch), "onset": float(onset), "duration": float(duration)}
            for pitch, onset, duration in zip(pitches, onsets, durations)
        ],
        "onset_predictions": onset_predictions.tolist(),
        "expected_notes": expected_notes,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
