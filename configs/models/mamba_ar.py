# SPDX-License-Identifier: Apache-2.0
"""Mamba-AR: autoregressive Mamba decoder (CNN encoder + bidirectional Mamba connector + Mamba decoder)."""
from configs.base import PRETRAINED_ENCODER
from models.mamba_models import VisionMambaAR
from trainers.mamba_ar import MambaARManager

MANAGER = MambaARManager

PARAMS = {
    "dataset_params": {
        "config": {
            "charset_mode": "seq2seq",  # adds <end> and <start> tokens to the charset
            "constraints": ["add_eot", "add_sot"],  # add end-of / start-of transcription tokens in labels
        },
    },
    "model_params": {
        "models": {"decoder": VisionMambaAR},
        # [state_dict name, checkpoint, learnable, strict]: start from a model pre-trained on synthetic lines
        "transfer_learning": {
            "encoder": ["encoder", PRETRAINED_ENCODER, True, True],
            "decoder": ["decoder", PRETRAINED_ENCODER, True, False],
        },
        "use_reset": False,
        "w_max": 5000,  # maximum width of the encoder output (2D positional embedding)
        "mamba_config": {
            "rms_norm": False,  # Whether to apply RMS normalization
            "fused_add_norm": True,  # fused implementation of addition and normalization
            "residual_in_fp32": False,  # keep residual connections in 32-bit floating point
            "dec_pred_dropout": 0.3,  # dropout rate before the decision layer
            "multimodal_connector": "v2",  # bidirectional Mamba connector between the encoder and the decoder
            "mc_layer": 1,  # number of connector layers
        },
    },
    "training_params": {
        "eval_on_valid_interval": 1,
        "train_metrics": ["loss_ce", "cer", "wer", "syn_max_lines"],
        "max_char_prediction": 200,  # maximum number of characters generated per image
    },
}
