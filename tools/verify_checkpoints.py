#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
Check that checkpoints are compatible with the code and configs of this repository, without any dataset.

For every checkpoint it
  1. builds the encoder and decoder described by the config,
  2. loads the weights with strict=True (any missing / unexpected key or shape mismatch fails),
  3. checks that the charset stored in the checkpoint equals the charset of the config (same characters, same order:
     a mismatch loads fine but silently decodes wrong characters),
  4. prints the number of parameters.

    python tools/verify_checkpoints.py --all                       # every file listed in EXPECTED, under --checkpoints-dir
    python tools/verify_checkpoints.py --config configs/mamba_ctc_fraktur.py --checkpoint path/to/best.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from configs._utils import load_config  # noqa: E402
from main import build_params, get_parser  # noqa: E402

# experiment -> checkpoint file expected under --checkpoints-dir
EXPECTED = {
    "mamba_ar_antiqua": "mamba_ar_antiqua/best.pt",
    "mamba_ar_fraktur": "mamba_ar_fraktur/best.pt",
    "mamba_ar_paragraph_1_10": "mamba_ar_paragraph_1_10/best.pt",
    "mamba_nar_antiqua": "mamba_nar_antiqua/best.pt",
    "mamba_nar_fraktur": "mamba_nar_fraktur/best.pt",
    "mamba_ctc_antiqua": "mamba_ctc_antiqua/best.pt",
    "mamba_ctc_fraktur": "mamba_ctc_fraktur/best.pt",
}


def count(module):
    return sum(p.numel() for p in module.parameters())


def verify(config_path, checkpoint_path):
    config = load_config(config_path)
    args = get_parser().parse_args(["--config", config_path, "--mode", "eval", "--checkpoint", checkpoint_path, "--cpu"])
    params = build_params(config, args)
    model_params = params["model_params"]
    charset = params["dataset_params"]["charset"]
    model_params["vocab_size"] = len(charset)
    model_params["device"] = "cpu"
    model_params["use_amp"] = False

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    problems, sizes = [], {}
    for name, cls in model_params["models"].items():
        model = cls(model_params)
        sizes[name] = count(model)
        try:
            model.load_state_dict(checkpoint[f"{name}_state_dict"], strict=True)
        except Exception as error:  # noqa: BLE001
            problems.append(f"{name}: {str(error).splitlines()[0]} ...")
    stored = checkpoint.get("charset")
    if stored is None:
        problems.append("charset: not stored in the checkpoint")
    elif list(stored) != list(charset):
        problems.append("charset: differs from the config (%d vs %d characters, %d positions differ)" % (
            len(stored), len(charset), sum(a != b for a, b in zip(stored, charset)) + abs(len(stored) - len(charset))))
    return problems, sizes, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="verify every experiment listed in EXPECTED")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()

    jobs = []
    if args.all:
        for name, rel in EXPECTED.items():
            jobs.append((os.path.join("configs", name + ".py"), os.path.join(args.checkpoints_dir, rel)))
    elif args.config and args.checkpoint:
        jobs.append((args.config, args.checkpoint))
    else:
        parser.error("use --all, or --config together with --checkpoint")

    failed = 0
    for config_path, checkpoint_path in jobs:
        label = os.path.splitext(os.path.basename(config_path))[0]
        if not os.path.isfile(checkpoint_path):
            print(f"[MISSING] {label}: {checkpoint_path}")
            failed += 1
            continue
        problems, sizes, ckpt = verify(config_path, checkpoint_path)
        total = sum(sizes.values()) / 1e6
        detail = ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in sizes.items())
        if problems:
            failed += 1
            print(f"[FAIL]    {label}: " + " | ".join(problems))
        else:
            print(f"[OK]      {label}: epoch {ckpt['epoch']}, {total:.2f}M parameters ({detail}), charset matches ({len(ckpt['charset'])} chars)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
