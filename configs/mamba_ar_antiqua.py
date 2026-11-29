# SPDX-License-Identifier: Apache-2.0
"""Mamba-AR on BnL Antiqua lines (10% of the training samples are synthetic)."""
from configs.base import build
from configs.datasets import bnl_lines_antiqua as dataset
from configs.models import mamba_ar as model
from configs.synthetic import SYNTHETIC_DATA

config = build(model, dataset, name="mamba_ar_antiqua", synthetic=SYNTHETIC_DATA)
