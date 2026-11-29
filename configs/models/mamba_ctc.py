# SPDX-License-Identifier: Apache-2.0
"""Mamba-CTC: stack of bidirectional Mamba blocks over the CNN feature sequence, trained with CTC."""
from configs.base import PRETRAINED_ENCODER
from core.scheduler import exponential_dropout_scheduler
from models.mamba_models import VisionMambaCTC
from trainers.mamba_ctc import MambaCTCManager

MANAGER = MambaCTCManager

PARAMS = {
    "dataset_params": {
        "config": {
            "charset_mode": "CTC",  # adds the CTC blank token
            "constraints": ["CTC_line"],  # pad images so that the CTC alignment is feasible
        },
    },
    "model_params": {
        "models": {"decoder": VisionMambaCTC},
        "transfer_learning": {
            "encoder": ["encoder", PRETRAINED_ENCODER, True, True],
        },
        "w_max": 1000,
        # Curriculum dropout: dropout rates grow from 0 to their nominal value over T gradient updates
        "dropout_scheduler": {
            "function": exponential_dropout_scheduler,
            "T": 5e4,
        },
    },
    "training_params": {
        "max_nb_epochs": 50000,
        "eval_on_valid_interval": 5,
        "train_metrics": ["loss_ctc", "cer", "wer"],
        "max_char_prediction": 200,
    },
}
