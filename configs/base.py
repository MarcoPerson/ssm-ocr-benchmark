# SPDX-License-Identifier: Apache-2.0
"""
Settings shared by every experiment of the benchmark.

An experiment is assembled with `build(model, dataset, ...)`:  base  +  dataset spec  +  model spec  +  overrides.
Paths (data, outputs, pre-trained encoder, text corpus) are NOT stored here: `main.py` fills them in
from its command-line arguments.
"""
import torch
from torch.optim import Adam

from configs._utils import merge
from core.ocr_dataset_manager import OCRDataset, OCRDatasetManager
from core.transforms import aug_config
from models.fcn_encoder import FCN_Encoder

# Placeholder replaced by main.py (--pretrained-encoder) when an experiment starts from pre-trained weights.
PRETRAINED_ENCODER = "<pretrained-encoder>"

BASE = {
    "dataset_params": {
        "dataset_manager": OCRDatasetManager,
        "dataset_class": OCRDataset,
        "config": {
            "load_in_memory": True,  # Load all images in CPU memory
            "worker_per_gpu": 4,  # Num of parallel processes per gpu for data loading
            "width_divisor": 8,  # Image width will be divided by 8
            "height_divisor": 32,  # Image height will be divided by 32
            "padding_value": 0,  # Image padding value
            "padding_token": None,  # Label padding value
            "normalize": True,  # Normalize with mean and variance of training dataset
            "padding": {
                "min_height": 100,  # Pad to reach at least this height
                "min_width": 1000,  # Pad to reach at least this width
                "min_pad": None,
                "max_pad": None,
                "mode": "br",  # Padding at bottom and right
                "train_only": False,  # Add padding at training time and evaluation time
            },
            "preprocessings": [
                {"type": "to_RGB"},  # grayscale image -> 3 channels with the same value
            ],
            "augmentation": aug_config(0.9, 0.1),
            "synthetic_data": None,
        },
    },

    "model_params": {
        "models": {
            "encoder": FCN_Encoder,
        },
        "input_channels": 3,  # number of channels of input image
        "dropout": 0.5,  # dropout rate for the CNN encoder
        "enc_dim": 256,  # dimension of extracted features
        "h_max": 500,  # maximum height of the encoder output (2D positional embedding)
        "use_2d_pe": True,  # use 2D positional embedding
        "mamba_config": {
            "d_model": 256,  # Dimension of the model
            "n_layer": 4,  # Number of Mamba layers
            "ssm_cfg": {
                "d_state": 256,  # Dimensionality of the state space model
                "expand": 6,
            },
            "dec_res_dropout": 0.4,  # dropout in the Mamba decoder layers
        },
    },

    "training_params": {
        "max_nb_epochs": 5000,  # maximum number of epochs before to stop
        "max_training_time": 3600 * 24 * 1.1,  # maximum time before to stop (in seconds)
        "load_epoch": "last",  # ["best", "last"]: last to continue training, best to evaluate
        "interval_save_weights": None,  # None: keep best and last only
        "batch_size": 4,  # mini-batch size for training
        "valid_batch_size": 4,  # mini-batch size for validation
        "test_batch_size": 4,  # mini-batch size for testing
        "use_amp": False,  # Enable automatic mixed precision
        "nb_gpu": torch.cuda.device_count(),
        "optimizers": {
            "all": {
                "class": Adam,
                "args": {
                    "lr": 0.0001,
                    "amsgrad": False,
                },
            },
        },
        "eval_on_valid": True,  # Whether to eval and log metrics on the validation set during training
        "eval_on_valid_interval": 1,  # Interval (in epochs) to evaluate during training
        "focus_metric": "cer",  # Metric used to select the best epoch
        "expected_metric_value": "low",  # ["high", "low"] What is best for the focus metric value
        "eval_metrics": ["cer", "wer"],  # Metrics computed on the validation set during training
        "force_cpu": False,  # True for debug purposes
    },
}


def build(model, dataset, name, training=None, dataset_config=None, synthetic=None):
    """
    Assemble the full configuration of one experiment.

    model:   a module of configs/models (decoder, trainer, model-specific settings)
    dataset: a module of configs/datasets (name, folder, charset)
    synthetic: None, or configs.synthetic.SYNTHETIC_DATA to mix synthetic samples in the training set
    training / dataset_config: optional per-experiment overrides of training_params / dataset_params.config
    """
    params = merge(
        BASE,
        model.PARAMS,
        {
            "dataset_params": {
                "charset": list(dataset.CHARSET),
                "remove_for_synthetic": list(dataset.REMOVE_FOR_SYNTHETIC),
                "datasets": {dataset.NAME: dataset.FOLDER},  # folder names, made absolute by main.py
                "train": {"name": f"{dataset.NAME}-train", "datasets": [(dataset.NAME, "train")]},
                "valid": {f"{dataset.NAME}-valid": [(dataset.NAME, "valid")]},
                "config": {"load_in_memory": getattr(dataset, "LOAD_IN_MEMORY", True)},
            },
            "training_params": {"set_name_focus_metric": f"{dataset.NAME}-valid"},
        },
        {"dataset_params": {"config": dataset_config or {}}, "training_params": training or {}},
    )
    if synthetic is not None:
        params["dataset_params"]["config"]["synthetic_data"] = merge(synthetic)
    return {"name": name, "manager": model.MANAGER, "params": params}
