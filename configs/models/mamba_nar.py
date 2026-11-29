# SPDX-License-Identifier: Apache-2.0
"""Mamba-NAR: non-autoregressive Mamba decoder (learned query slots + cross-attention, cross-entropy)."""
from configs.base import PRETRAINED_ENCODER
from models.mamba_models import VisionMambaNAR
from trainers.mamba_nar import MambaNARManager

MANAGER = MambaNARManager

MAX_CHARS = 500  # number of learned query slots = maximum transcription length (labels are padded to it)

PARAMS = {
    "dataset_params": {
        "config": {
            "charset_mode": "seq2seq",
            "constraints": ["add_eot", "add_sot"],
            "exact_padding": MAX_CHARS,  # pad every label to MAX_CHARS
        },
    },
    "model_params": {
        "models": {"decoder": VisionMambaNAR},
        "transfer_learning": {
            "encoder": ["encoder", PRETRAINED_ENCODER, True, True],
        },
        "use_reset": False,
        "w_max": 1000,
        "mamba_config": {
            "rms_norm": False,
            "fused_add_norm": True,
            "residual_in_fp32": False,
            "dec_pred_dropout": 0.3,
            "multimodal_connector": "v2",
            "mc_layer": 1,
            "max_char_prediction": MAX_CHARS,
        },
    },
    "training_params": {
        "eval_on_valid_interval": 3,
        "train_metrics": ["loss_ce", "cer", "wer", "syn_max_lines"],
        "max_char_prediction": MAX_CHARS,
    },
}
