# SPDX-License-Identifier: Apache-2.0
"""Mamba-AR on BnL Fraktur lines (10% of the training samples are synthetic)."""
from configs.base import build
from configs.datasets import bnl_lines_fraktur as dataset
from configs.models import mamba_ar as model
from configs.synthetic import SYNTHETIC_DATA

config = build(model, dataset, name="mamba_ar_fraktur", synthetic=SYNTHETIC_DATA)
