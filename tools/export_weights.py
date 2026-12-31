#!/usr/bin/env python
"""Export a basismixer PyTorch checkpoint to safetensors.

Development-only tool. The Rust crate never needs Python or PyTorch; this
script converts the bundled checkpoint into the flat f32 tensor file that
`TempoModel` loads at runtime.

Usage:
    python tools/export_weights.py --model-dir /path/to/basismixer/asset
"""

import argparse
import json
import struct
from collections import OrderedDict
from pathlib import Path

import torch

TENSOR_NAMES = [
    "in_mean",
    "in_std",
    "out_mean",
    "out_std",
    "rnn.weight_ih_l0",
    "rnn.weight_hh_l0",
    "rnn.bias_ih_l0",
    "rnn.bias_hh_l0",
    "rnn.weight_ih_l0_reverse",
    "rnn.weight_hh_l0_reverse",
    "rnn.bias_ih_l0_reverse",
    "rnn.bias_hh_l0_reverse",
    "dense.weight",
    "dense.bias",
    "output.weight",
    "output.bias",
]


def write_safetensors(tensors, metadata, out_path):
    """Write a minimal safetensors file containing only f32 tensors."""
    header = {"__metadata__": metadata}
    payloads = []
    offset = 0

    for name, tensor in tensors.items():
        array = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
        payload = array.tobytes(order="C")
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        payloads.append(payload)
        offset += len(payload)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # The safetensors spec requires the header to be padded to 8 bytes.
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for payload in payloads:
            handle.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Directory containing config.json and model_params.pth",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("assets/model.safetensors"),
        help="Destination safetensors file",
    )
    args = parser.parse_args()

    config = json.loads((args.model_dir / "config.json").read_text())
    checkpoint = torch.load(
        args.model_dir / "model_params.pth",
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    state = checkpoint["state_dict"]

    missing = [name for name in TENSOR_NAMES if name not in state]
    if missing:
        raise KeyError(f"checkpoint is missing tensors: {missing}")

    tensors = OrderedDict((name, state[name]) for name in TENSOR_NAMES)
    metadata = {
        "format": "pt",
        "source": "basismixer vienna_4x22_velocity_trend-beat_period_standardized-onsetwise",
        "tempo_output": "beat_period_standardized",
        "input_type": config["args"]["input_type"],
    }
    write_safetensors(tensors, metadata, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
