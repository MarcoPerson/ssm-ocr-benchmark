# SPDX-License-Identifier: Apache-2.0
"""BnL line-level dataset, Fraktur text lines."""

NAME = "FRAKTUR"  # dataset key used in the config ("FRAKTUR-train", "FRAKTUR-valid", ...)
FOLDER = "bnl_lines_fraktur"  # folder created by tools/prepare_dataset.py, inside --data-root

# Character set: the ORDER defines the token indices, so it must match the one the checkpoints were trained with.
CHARSET = [
    ' ', '!', '%', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '=', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
    'V', 'W', 'X', 'Y', 'Z', '[', ']', '_', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '§', '«', '°', '»', '½', 'Ä', 'É', 'Ö', 'Ü', 'ß', 'à', 'á',
    'â', 'ä', 'æ', 'ç', 'è', 'é', 'ê', 'ë', 'î', 'ï', 'ò', 'ó', 'ô', 'ö', 'ù', 'ú', 'û', 'ü', 'œ', 'ǒ', 'ǔ', '’', '‚',
    '“', '”', '„', '‟', '⸗', '"', '#', '&', "'", '@', '^', '{', '|', '}'
]

# characters that cannot be rendered by the synthetic-data fonts
REMOVE_FOR_SYNTHETIC = [
    '½', 'Ä', 'á', 'ò', 'ó', 'ú', 'ǒ', 'ǔ', '’', '‚', '“', '”', '„', '‟', '⸗'
]
