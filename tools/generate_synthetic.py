#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
Generate a synthetic dataset by rendering the texts of an existing dataset with random fonts, colours and paddings.

    # one synthetic image per text line
    python tools/generate_synthetic.py --type lines --dataset bnl_paragraph_1_10 --name bnl_synthetic_lines

    # synthetic paragraphs of 15 lines
    python tools/generate_synthetic.py --type paragraphs --dataset bnl_paragraph_1_10 --name bnl_synthetic_paragraphs --lines 15

The texts of the train / valid / test splits of the source dataset are rendered split by split, and the new dataset
(images + labels.pkl) is written next to the source, inside --data-root. Fonts: every .ttf file found in --fonts-dir
that contains all the characters of the dataset's charset.
"""
import argparse
import importlib
import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from configs._utils import merge  # noqa: E402
from configs.base import BASE  # noqa: E402
from core.ocr_manager import OCRManager  # noqa: E402
from core.transforms import line_aug_config  # noqa: E402

DATASETS = ["bnl_lines_antiqua", "bnl_lines_fraktur", "bnl_paragraph_1_10"]

# Rendering settings (sizes and paddings are ratios of the text size). The only difference between lines and
# paragraphs is the maximum right padding.
RENDERING = {
    "background_color_default": (255, 255, 255),
    "text_color_default": (0, 0, 0),
    "color_mode": "RGB",
    "font_size_min": 30,
    "font_size_max": 50,
    "padding_left_ratio_min": 0.02,
    "padding_left_ratio_max": 0.1,
    "padding_right_ratio_min": 0.02,
    "padding_top_ratio_min": 0.02,
    "padding_top_ratio_max": 0.2,
    "padding_bottom_ratio_min": 0.02,
    "padding_bottom_ratio_max": 0.2,
}
PADDING_RIGHT_MAX = {"lines": 0.8, "paragraphs": 0.1}


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--type", required=True, choices=["lines", "paragraphs"])
    parser.add_argument("--dataset", default="bnl_paragraph_1_10", choices=DATASETS, help="source dataset (gives the charset)")
    parser.add_argument("--source", default=None, help="source folder inside --data-root (default: the folder of --dataset)")
    parser.add_argument("--name", required=True, help="name of the generated dataset (created inside --data-root)")
    parser.add_argument("--data-root", default="data/formatted")
    parser.add_argument("--fonts-dir", default="Fonts", help="folder searched for .ttf fonts")
    parser.add_argument("--lines", type=int, default=15, help="lines per synthetic paragraph (--type paragraphs)")
    return parser.parse_args()


def build_params(args, log_dir):
    dataset = importlib.import_module("configs.datasets." + args.dataset)
    rendering = dict(RENDERING, padding_right_ratio_max=PADDING_RIGHT_MAX[args.type], fonts_dir=args.fonts_dir)
    return merge(BASE, {
        "dataset_params": {
            "charset": list(dataset.CHARSET),
            "remove_for_synthetic": [],
            "datasets": {dataset.NAME: os.path.join(args.data_root, args.source or dataset.FOLDER)},
            "train": {"name": f"{dataset.NAME}-train", "datasets": [(dataset.NAME, "train")]},
            "valid": {f"{dataset.NAME}-valid": [(dataset.NAME, "valid")]},
            "config": {
                "load_in_memory": False,
                "padding_token": 1000,
                "charset_mode": "CTC",
                "constraints": [],
                "augmentation": line_aug_config(0.9, 0.1),
                "synthetic_data": {"config": rendering},
            },
        },
        "model_params": {"models": {}},
        "training_params": {"output_folder": log_dir, "batch_size": 1, "force_cpu": True, "use_amp": False},
    })


def main():
    args = get_args()
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    with tempfile.TemporaryDirectory() as log_dir:  # the manager wants an output folder, nothing useful goes in it
        manager = OCRManager(build_params(args, log_dir))
        if args.type == "lines":
            manager.generate_syn_line_dataset(args.name)
        else:
            manager.generate_syn_para_dataset_alternative(args.name, lines=args.lines)


if __name__ == "__main__":
    main()
