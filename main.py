#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
Train or evaluate one of the Mamba OCR models of the benchmark.

    # train, then evaluate the best epoch on the test split
    python main.py --config configs/mamba_ar_antiqua.py --mode train --data-root data/formatted

    # evaluate a released checkpoint
    python main.py --config configs/mamba_ar_antiqua.py --mode eval --data-root data/formatted \
        --checkpoint checkpoints/mamba_ar_antiqua/best_78.pt --split test
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs._utils import load_config  # noqa: E402
from configs.base import PRETRAINED_ENCODER  # noqa: E402


def get_parser():
    parser = argparse.ArgumentParser(description="Train / evaluate the Mamba OCR models (AR, NAR, CTC)")
    parser.add_argument("--config", required=True, help="experiment file, e.g. configs/mamba_ar_antiqua.py")
    parser.add_argument("--mode", required=True, choices=["train", "eval"],
                        help="train: train (resumes if possible) then evaluate the best epoch; eval: evaluate --checkpoint")
    parser.add_argument("--data-root", default="data/formatted", help="folder holding the datasets prepared by tools/prepare_dataset.py")
    parser.add_argument("--output-dir", default=None, help="logs, checkpoints and results (default: outputs/<experiment name>)")
    parser.add_argument("--checkpoint", default=None, help="checkpoint (.pt) to evaluate, required with --mode eval")
    parser.add_argument("--split", default="test", choices=["valid", "test"], help="split evaluated at the end (default: test)")
    parser.add_argument("--pretrained-encoder", default="checkpoints/pretrained/synthetic_lines_pretrained.pt",
                        help="weights the training starts from (see README, 'Pre-trained encoder')")
    parser.add_argument("--synthetic-text", default="data/wikipedia_lines_train.txt",
                        help="text corpus (one sentence per line) for experiments that use synthetic data")
    parser.add_argument("--fonts-dir", default="Fonts", help="folder of .ttf fonts used to render synthetic samples")
    parser.add_argument("--save-predictions", action="store_true", help="write the predicted transcriptions of Mamba-AR to <output-dir>/predictions")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases (off by default)")
    parser.add_argument("--wandb-project", default="ssm-ocr-benchmark")
    parser.add_argument("--cpu", action="store_true", help="run on CPU (debugging)")
    parser.add_argument("--test-batch-size", type=int, default=None, help="override test_batch_size of the config")
    parser.add_argument("--init-checkpoint", default=None,
                        help="start training from the weights of this checkpoint (fresh optimizer, epoch 0), instead of --pretrained-encoder")
    parser.add_argument("--run-name", default=None, help="name of the run in logs and Weights & Biases (default: the config name)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one setting of the config, e.g. --set training_params.optimizers.all.args.lr=5e-5 "
                             "(dotted path, JSON value; repeatable; list items cannot be addressed)")
    parser.add_argument("--max-training-time", type=float, default=None,
                        help="stop training after this many seconds, then evaluate (the config's limit is used otherwise)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override max_nb_epochs of the config (debugging)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def get_args():
    parser = get_parser()
    args = parser.parse_args()
    if args.mode == "eval" and not args.checkpoint:
        parser.error("--mode eval requires --checkpoint")
    return args


def build_params(config, args):
    """Fill the paths and run options of the experiment `config` from the command line."""
    params = config["params"]
    dataset_params, model_params, training_params = params["dataset_params"], params["model_params"], params["training_params"]

    dataset_params["datasets"] = {name: os.path.join(args.data_root, folder) for name, folder in dataset_params["datasets"].items()}
    synthetic = dataset_params["config"].get("synthetic_data")
    if synthetic:
        synthetic["train_synthetic_path"] = args.synthetic_text
        synthetic["config"]["fonts_dir"] = args.fonts_dir

    transfer = model_params.get("transfer_learning")
    if transfer:
        for entry in transfer.values():
            if entry[1] == PRETRAINED_ENCODER:
                entry[1] = args.pretrained_encoder
    if args.mode == "eval":
        model_params["transfer_learning"] = None  # the weights come from --checkpoint
        dataset_params["config"]["synthetic_data"] = None  # synthetic samples are only used for training

    output_dir = args.output_dir or os.path.join("outputs", config["name"])
    training_params["output_folder"] = output_dir
    training_params["use_wandb"] = args.wandb
    training_params["wandb_project"] = args.wandb_project
    training_params["force_cpu"] = args.cpu
    if args.test_batch_size is not None:
        training_params["test_batch_size"] = args.test_batch_size
    if args.max_training_time is not None:
        training_params["max_training_time"] = args.max_training_time
    training_params["experiment_name"] = args.run_name or config["name"]
    if args.max_epochs is not None:
        training_params["max_nb_epochs"] = args.max_epochs
    if args.save_predictions:
        training_params["predictions_dir"] = os.path.join(output_dir, "predictions")
    if args.mode == "eval":
        training_params["checkpoint_path"] = args.checkpoint
    if args.init_checkpoint and args.mode == "train":
        # start from the weights of an existing checkpoint: every module is loaded strictly
        model_params["transfer_learning"] = {name: [name, args.init_checkpoint, True, True] for name in model_params["models"]}
    for override in args.overrides:
        apply_override(params, override)
    return params


def apply_override(params, override):
    """--set a.b.c=VALUE : VALUE is read as JSON (5e-5, 0.2, true, "text"), or kept as a string."""
    key, sep, raw = override.partition("=")
    if not sep:
        raise SystemExit(f"--set expects KEY=VALUE, got '{override}'")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    node = params
    parts = key.split(".")
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise SystemExit(f"--set {key}: '{part}' does not exist in the config")
        node = node[part]
    if not isinstance(node, dict):
        raise SystemExit(f"--set {key}: cannot set a key inside a non-dictionary")
    node[parts[-1]] = value
    print(f"[override] {key} = {value!r}", flush=True)


def main():
    args = get_args()
    config = load_config(args.config)
    params = build_params(config, args)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    manager = config["manager"](params)
    manager.load_model()  # train: resumes from <output-dir>/checkpoints/last_*.pt if it exists

    if args.mode == "train":
        manager.train()
        # reload the weights giving the best CER on the validation set
        params["training_params"]["load_epoch"] = "best"
        manager.load_model()

    metrics = ["cer", "wer", "time"]
    for dataset_name in params["dataset_params"]["datasets"].keys():
        manager.predict("{}-{}".format(dataset_name, args.split), [(dataset_name, args.split), ], metrics, output=True)


if __name__ == "__main__":
    main()
