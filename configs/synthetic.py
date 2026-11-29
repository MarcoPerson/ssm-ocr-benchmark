# SPDX-License-Identifier: Apache-2.0
"""
On-the-fly synthetic text-line / paragraph generation used to pre-train or regularise some experiments.

Handwriting-like text lines are rendered with random fonts and colours from a plain-text corpus
(one sentence per line, --synthetic-text) and mixed with real samples: `real_data_proba` is the
probability to keep the real sample.
"""

SYNTHETIC_DATA = {
    'config': {
        'background_color_default': (255, 255, 255),
        'color_mode': 'RGB',
        'font_size_max': 45,
        'font_size_min': 35,
        'padding_bottom_ratio_max': 0.1,
        'padding_bottom_ratio_min': 0.02,
        'padding_left_ratio_max': 0.05,
        'padding_left_ratio_min': 0.0,
        'padding_right_ratio_max': 0.2,
        'padding_right_ratio_min': 0.02,
        'padding_top_ratio_max': 0.1,
        'padding_top_ratio_min': 0.02,
        'text_color_default': (0, 0, 0),
    },
    'max_chars_per_line': 150,
    'max_nb_lines': 1,
    'min_nb_lines': 1,
    'mode': 'para_hw_to_printed',
    'padding_value': 255,
    'real_data_proba': 0.9,
}

# Paragraph-level variant: up to 10 synthetic lines per paragraph; 30% of the samples are kept real, so 70% are synthetic.
SYNTHETIC_DATA_PARAGRAPH = {
    **SYNTHETIC_DATA,
    'max_nb_lines': 10,
    'max_chars_per_line': 100,
    'real_data_proba': 0.3,
}
