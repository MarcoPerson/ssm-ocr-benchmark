# SPDX-License-Identifier: Apache-2.0
"""BnL paragraph-level dataset, paragraphs of 1 to 10 lines (the subset evaluated in the paper)."""

NAME = "BNL"  # dataset key used in the config ("BNL-train", "BNL-valid", ...)
FOLDER = "bnl_1_10_lines"  # folder created by tools/prepare_dataset.py, inside --data-root

# Character set: the ORDER defines the token indices, so it must match the one the checkpoints were trained with.
CHARSET = [
    '\n', ' ', '!', '"', '#', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5',
    '6', '7', '8', '9', ':', ';', '=', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', ']', '^', '_', 'a', 'b', 'c', 'd', 'e', 'f', 'g',
    'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '§',
    '«', '°', '»', 'À', 'Â', 'Ç', 'È', 'É', 'Ê', 'Ï', 'Ñ', 'Ô', 'Ö', 'Û', 'Ü', 'ß', 'à', 'â', 'ä', 'æ', 'ç', 'è', 'é',
    'ê', 'ë', 'î', 'ï', 'ñ', 'ô', 'ö', 'ù', 'û', 'ü', 'ÿ', 'Œ', 'œ'
]

# characters that cannot be rendered by the synthetic-data fonts
REMOVE_FOR_SYNTHETIC = []

# the paragraphs are large: images are read from disk instead of being kept in memory
LOAD_IN_MEMORY = False
