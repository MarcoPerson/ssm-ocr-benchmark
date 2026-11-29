# SPDX-License-Identifier: Apache-2.0
"""Mamba-CTC on BnL Fraktur lines (10% of the training samples are synthetic)."""
from configs.base import build
from configs.datasets import bnl_lines_fraktur as dataset
from configs.models import mamba_ctc as model
from configs.synthetic import SYNTHETIC_DATA

config = build(model, dataset, name="mamba_ctc_fraktur", synthetic=SYNTHETIC_DATA)
