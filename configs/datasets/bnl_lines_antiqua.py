# SPDX-License-Identifier: Apache-2.0
"""BnL line-level dataset, Antiqua text lines."""

NAME = "ANTIQUA"  # dataset key used in the config ("ANTIQUA-train", "ANTIQUA-valid", ...)
FOLDER = "bnl_lines_antiqua"  # folder created by tools/prepare_dataset.py, inside --data-root

# Character set: the ORDER defines the token indices, so it must match the one the checkpoints were trained with.
CHARSET = [
    ' ', '!', '%', '&', '(', ')', '*', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '=', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U',
    'V', 'W', 'X', 'Y', 'Z', '[', ']', '_', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '|', '§', '«', '°', '»', '½', 'Æ', 'È', 'É', 'Ü', 'ß', 'à',
    'á', 'â', 'ä', 'æ', 'ç', 'è', 'é', 'ê', 'ë', 'ì', 'í', 'î', 'ï', 'ò', 'ó', 'ô', 'ö', 'ù', 'ú', 'û', 'ü', 'œ', '’',
    '‚', '“', '”', '„', '✝', '⸗', '"', '#', "'", '+', '@', '^', '{', '}'
]

# characters that cannot be rendered by the synthetic-data fonts
REMOVE_FOR_SYNTHETIC = [
    '½', 'Æ', 'á', 'ì', 'í', 'ò', 'ó', 'ú', '’', '‚', '“', '”', '„', '✝', '⸗'
]
