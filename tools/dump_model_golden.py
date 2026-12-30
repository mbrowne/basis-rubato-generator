#!/usr/bin/env python
"""Dump model-only golden inputs/outputs for the Rust tests.

Development-only tool. It runs the bundled PyTorch model on onset-aggregated
basis rows extracted from a real score, so the Rust BiGRU implementation can be
validated independently of MusicXML parsing and feature extraction.

Usage:
    PYTHONPATH=/path/to/basismixer python tools/dump_model_golden.py \
        --model-dir /path/to/basismixer/asset \
        --score /path/to/score.musicxml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from basismixer.predictive_models import construct_model
from basismixer.utils import get_unique_onset_idxs, notewise_to_onsetwise
from bin.render_performance import compute_basis_from_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Directory containing config.json and model_params.pth",
    )
    parser.add_argument(
        "--score",
        required=True,
        type=Path,
        help="MusicXML score used to produce realistic basis rows",
    )
    parser.add_argument(
        "--onsets",
        type=int,
        default=12,
        help="Number of evenly spaced onset rows to include",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tests/data/model_golden.json"),
        help="Destination JSON fixture",
    )
    args = parser.parse_args()

    config = json.loads((args.model_dir / "config.json").read_text())
    checkpoint = torch.load(
        args.model_dir / "model_params.pth",
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    model = construct_model(config, checkpoint["state_dict"])

    basis, part = compute_basis_from_score(
        str(args.score), config["args"]["input_names"]
    )
    score_onsets = part.beat_map([note.start.t for note in part.notes_tied])
    onset_indices = get_unique_onset_idxs(score_onsets)
    onset_basis = notewise_to_onsetwise(basis, onset_indices)

    count = min(args.onsets, len(onset_basis))
    selected = np.linspace(0, len(onset_basis) - 1, count).round().astype(int)
    selected_basis = onset_basis[selected]
    predictions = model.predict(selected_basis)

    golden = {
        "source_score": str(args.score),
        "source_onset_indices": selected.tolist(),
        "input_names": config["args"]["input_names"],
        "basis": selected_basis.tolist(),
        "expected_tempo": predictions["beat_period_standardized"]
        .astype(np.float64)
        .tolist(),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
