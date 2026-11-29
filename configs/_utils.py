# SPDX-License-Identifier: Apache-2.0
import copy
import importlib.util
import os


def merge(base, *overrides):
    """Deep-merge dictionaries: later ones win, nested dictionaries are merged key by key."""
    out = copy.deepcopy(base)
    for override in overrides:
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
    return out


def load_config(path):
    """Import a config file (e.g. configs/mamba_ar_antiqua.py) and return its `config` dictionary."""
    name = "config_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config
