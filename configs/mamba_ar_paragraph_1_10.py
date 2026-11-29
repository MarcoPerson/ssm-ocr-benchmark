# SPDX-License-Identifier: Apache-2.0
"""Mamba-AR on BnL paragraphs of 1 to 10 lines (70% of the training samples are synthetic paragraphs of 1 to 10 lines)."""
from configs.base import build
from configs.datasets import bnl_paragraph_1_10 as dataset
from configs.models import mamba_ar as model
from configs.synthetic import SYNTHETIC_DATA_PARAGRAPH

config = build(
    model, dataset, name="mamba_ar_paragraph_1_10", synthetic=SYNTHETIC_DATA_PARAGRAPH,
    training={
        "batch_size": 1,
        "valid_batch_size": 1,
        "test_batch_size": 1,
        "max_char_prediction": 1000,  # paragraphs are longer than lines
        "max_training_time": 3600 * 24 * 0.9,
    },
)
