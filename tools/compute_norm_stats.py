#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
Compute the per-channel mean and standard deviation of the training images of a dataset, the values the models
were trained with (images are normalised with them), and write them to norm_stats.json for predict.py.

    python tools/compute_norm_stats.py --data-root data/formatted
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from configs._utils import load_config  # noqa: E402
from main import build_params, get_parser  # noqa: E402

DATASETS = {"antiqua": "configs/mamba_ctc_antiqua.py", "fraktur": "configs/mamba_ctc_fraktur.py"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data/formatted")
    parser.add_argument("--output", default="norm_stats.json")
    args = parser.parse_args()

    stats = {}
    for name, config_path in DATASETS.items():
        run_args = get_parser().parse_args(["--config", config_path, "--mode", "eval", "--checkpoint", "-",
                                            "--data-root", args.data_root, "--cpu"])
        dataset_params = build_params(load_config(config_path), run_args)["dataset_params"]
        dataset_params.update({"batch_size": 1, "num_gpu": 0, "worker_per_gpu": 0})
        manager = dataset_params["dataset_manager"](dataset_params)
        manager.load_datasets()  # computes the statistics of the training split
        stats[name] = {"mean": [float(v) for v in dataset_params["config"]["mean"]],
                       "std": [float(v) for v in dataset_params["config"]["std"]]}
        print(name, stats[name])
    with open(args.output, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
