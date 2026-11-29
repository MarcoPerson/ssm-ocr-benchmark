<h2 align="center">
  State-Space Models vs. Transformers &amp; BiLSTMs: A Benchmark for Historical Newspaper OCR
</h2>

<p align="center">
  <a href="LICENSE">
    <img alt="license" src="https://img.shields.io/badge/license-apache%202.0-blue?style=for-the-badge">
  </a>

  <a href="https://arxiv.org/abs/2604.00725">
    <img alt="arxiv" src="https://img.shields.io/badge/-paper-gray?style=for-the-badge&logo=arxiv&labelColor=red">
  </a>

  <a href="https://zenodo.org/records/24636753">
    <img alt="weights" src="https://img.shields.io/badge/-weights-blue?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=0B6BAE&color=1682D4">
  </a>

  <a href="https://zenodo.org/records/22144025">
    <img alt="data" src="https://img.shields.io/badge/-data-blue?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=0B6BAE&color=1682D4">
  </a>

  <a href="https://huggingface.co/spaces/MarcoPerson/ssm-ocr-benchmark">
    <img alt="space" src="https://img.shields.io/badge/-SPACE-orange?style=for-the-badge&logo=huggingface&logoColor=white&labelColor=FF5500&color=orange">
  </a>
</p>

<p align="center">
  📄 This is the official implementation of the paper:
  <br>
  <a href="https://arxiv.org/abs/2604.00725">A Benchmark of State-Space Models vs. Transformers and BiLSTM-based Models for Historical Newspaper OCR</a>
</p>

<p align="center">
  Merveilles Agbeti-Messan, Stéphane Nicolas, Pierrick Tranouez, Clément Chatelain and Thierry Paquet
</p>

<p align="center">
  LITIS UR4108, University of Rouen Normandy
  <br>
  🏆 Best Paper Award, ICDAR 2026
</p>

This repository contains the code of the three Mamba OCR models of the paper (Mamba-AR,
Mamba-NAR and Mamba-CTC), the training and evaluation pipeline, the configuration of every experiment, and a tool that
checks released checkpoints against the code.

## Key results

- Line level: about 2% CER for all neural models. Mamba-AR matches DAN at 1.83% CER while running 2.9x faster.
- Paragraph level: Mamba-AR is within 0.83% CER of DAN (6.07% vs 5.24%) and runs 2.05x faster.
- Memory at 1,000-character sequences: Mamba grows by 1.26x, DAN by 2.30x.

<p align="center">
  <img src="assets/tradeoff.png" alt="Accuracy-efficiency trade-off of the models on line-level Antiqua and Fraktur recognition: character error rate against inference latency" width="640">
</p>

All tables, the baselines (VAN, DAN, DANIEL, TrOCR, PERO-OCR, Tesseract, Gemini) and the analyses are in the paper, which
is the reference for every result. This repository releases the Mamba models; it does not contain the baselines.

## Models

All three models share the same CNN encoder (taken from DAN, 256-dimensional feature map) and the same Mamba settings
(`d_model` 256, 4 layers, `d_state` 256, expansion factor 6). The architectures and their sizes are described in the
paper (Section 3 and Table 1).

| Model | Between encoder and output | Output | Loss |
|---|---|---|---|
| **Mamba-AR** | 1 bidirectional Mamba connector layer, then a 4-layer Mamba decoder over [visual features ; previous characters] | next character, greedy decoding with the Mamba state cache | cross-entropy |
| **Mamba-NAR** | the same connector, then 500 learned query slots refined by 2 cross-attention blocks, then a 4-layer Mamba | all characters at once (500 slots) | cross-entropy |
| **Mamba-CTC** | 4 bidirectional blocks, each with two separate Mambas (forward and flipped), directly on the feature sequence | one prediction per image column, greedy CTC decoding | CTC |

The decoders are defined in [`models/mamba_models.py`](models/mamba_models.py) (`VisionMambaAR`, `VisionMambaNAR`,
`VisionMambaCTC`) and share their building blocks (`MixerModel`, the connector, the positional encoding).

## Repository layout

| Path | Content |
|---|---|
| `main.py` | single entry point: `--mode train` or `--mode eval` |
| `configs/` | one file per experiment (`mamba_ar_antiqua.py`, ...), assembled from `base.py`, `datasets/` and `models/` |
| `models/` | `fcn_encoder.py` (CNN encoder), `mamba_models.py` (the three decoders) |
| `trainers/` | training and decoding loops: `mamba_ar.py`, `mamba_nar.py`, `mamba_ctc.py` |
| `core/` | generic training manager, dataset manager, metrics, augmentation |
| `tools/prepare_dataset.py` | converts the Zenodo archives to the folder layout read by the code |
| `predict.py` | transcribes line images with a Mamba-CTC or Mamba-NAR checkpoint (command line or Python) |
| `norm_stats.json` | mean and standard deviation of the training images, used by `predict.py` |
| `tools/compute_norm_stats.py` | computes `norm_stats.json` from the datasets |
| `tools/verify_checkpoints.py` | checks checkpoints against the code and configs |
| `tools/generate_synthetic.py` | renders the texts of a dataset with random fonts to make synthetic line / paragraph datasets |
| `tools/resize_dpi.py` | resamples images from one resolution to another (e.g. 300 to 150 DPI) |
| `checkpoints/` | released weights (not in git), see below |

## Installation

A CUDA GPU is required (the Mamba kernels run on the GPU). The results were produced with Python 3.10, PyTorch 2.2.2
(CUDA 12.1) and `mamba-ssm` 2.1.0.

```
conda create -n ssm-ocr python=3.10 -y
conda activate ssm-ocr

# PyTorch with CUDA 12.1
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121

# nvcc is needed to build the Mamba kernels
conda install nvidia::cuda-toolkit=12.1 -y

pip install -r requirements.txt
```

Check the installation:

```
python -c "import torch, mamba_ssm; print(torch.__version__, torch.cuda.is_available())"
```

`wandb` is only needed if you pass `--wandb`.

## Data

The datasets are on Zenodo: <https://zenodo.org/records/22144025> (CC BY 4.0). Please also acknowledge the
Bibliothèque nationale du Luxembourg ([BnL](https://data.bnl.lu/data/historical-newspapers/)).

| Archive | Content | train / valid / test | Size |
|---|---|---|---|
| `bnl_lines_antiqua.zip` | Antiqua text lines | 13,497 / 964 / 4,821 | 1.0 GB |
| `bnl_lines_fraktur.zip` | Fraktur text lines | 9,817 / 701 / 3,507 | 859.8 MB |
| `bnl_1_10_lines.zip` | paragraphs of 1 to 10 lines, the subset evaluated in the paper | 13,013 / 1,156 / 976 | 856.4 MB |
| `bnl_paragraph_full.zip` | all paragraphs, 1 to 135 lines | 20,604 / 1,795 / 1,540 | 8.3 GB |

The `test` split of `bnl_1_10_lines` (976 paragraphs) is the manually corrected gold standard.

Each archive contains `images/{train,valid,test}/*.png` and `labels/{train,valid,test}/*.txt`. The code reads a
single `labels.pkl` per dataset instead, so convert each archive once:

```
python tools/prepare_dataset.py --src bnl_lines_antiqua.zip --dst data/formatted/bnl_lines_antiqua
python tools/prepare_dataset.py --src bnl_lines_fraktur.zip --dst data/formatted/bnl_lines_fraktur
python tools/prepare_dataset.py --src bnl_1_10_lines.zip    --dst data/formatted/bnl_1_10_lines
```

The folder names matter: they are the ones the configs refer to. `--src` also accepts an already extracted folder (add
`--link` to symlink the images instead of copying them). The script was tested by rebuilding two datasets
from their original format: the labels came out identical.

## Checkpoints

The weights are on Zenodo: https://zenodo.org/records/24636753 (DOI 10.5281/zenodo.24636753). They are shared as a
reference for the community.

```bash
wget "https://zenodo.org/records/24636753/files/checkpoints.zip?download=1" -O checkpoints.zip
```

Extract the archive at the root of the repository:

```
checkpoints/
├── mamba_ar_antiqua/best.pt
├── mamba_ar_fraktur/best.pt
├── mamba_ar_paragraph_1_10/best.pt
├── mamba_nar_antiqua/best.pt
├── mamba_nar_fraktur/best.pt
├── mamba_ctc_antiqua/best.pt
├── mamba_ctc_fraktur/best.pt
└── pretrained/synthetic_lines_pretrained.pt     # only needed to train, see below
```

These weights are shared as a reference for the community.

Verify them against the code (no dataset needed):

```
python tools/verify_checkpoints.py --all
```

For every checkpoint this builds the model from its config, loads the weights with `strict=True`, and checks that the
character set stored in the checkpoint equals the config's (same characters in the same order). That last check
matters: two charsets of the same size load without error but decode wrong characters, for example Fraktur weights
under the Antiqua config.

The weights of two baselines of the paper, DAN and VAN, for the same three datasets
(`baselines/{dan,van}_{antiqua,fraktur,paragraph_1_10}/best.pt`) are provided in a second archive, [`baselines.zip`](https://zenodo.org/records/24636753/files/baselines.zip?download=1) (same Zenodo record).
They are meant to be loaded with the original code of these models: this repository does not contain it.

### Pre-trained encoder

Training starts from a model pre-trained on synthetic text lines (`checkpoints/pretrained/synthetic_lines_pretrained.pt`,
a Mamba-AR line model trained for 1,947 epochs). Mamba-NAR and Mamba-CTC take its CNN encoder; Mamba-AR takes its
encoder and its decoder. It is **not** needed to evaluate a checkpoint, only to train. Use `--pretrained-encoder` to point
to another location.

## Usage

Run every command from the root of the repository.

Evaluate a checkpoint on the test split:

```
python main.py --config configs/mamba_ar_antiqua.py --mode eval \
    --checkpoint checkpoints/mamba_ar_antiqua/best.pt --data-root data/formatted --split test
```

Train, then evaluate the best epoch (selected on the validation CER):

```
python main.py --config configs/mamba_ar_antiqua.py --mode train --data-root data/formatted
```

As in the paper, the evaluation batch size is 4 for line-level and 1 for paragraph-level recognition (set in the configs,
`--test-batch-size` overrides it).

Training resumes automatically if `outputs/<experiment>/checkpoints/last_*.pt` exists. Logs, checkpoints and
results go to `outputs/<experiment>/` (change it with `--output-dir`). The final metrics (CER, WER, time per sample) are printed and
written to `outputs/<experiment>/results/`.

| Option | Meaning |
|---|---|
| `--config` | experiment file in `configs/` |
| `--mode {train,eval}` | train then evaluate, or evaluate `--checkpoint` |
| `--data-root` | folder holding the datasets prepared by `tools/prepare_dataset.py` (default `data/formatted`) |
| `--checkpoint` | checkpoint to evaluate (required with `--mode eval`) |
| `--split {valid,test}` | split evaluated at the end (default `test`) |
| `--output-dir` | where runs are written (default `outputs/<experiment>`) |
| `--pretrained-encoder` | weights training starts from |
| `--synthetic-text` | text corpus, one sentence per line, for experiments that mix in synthetic samples |
| `--fonts-dir` | `.ttf` fonts used to render synthetic samples (default `Fonts/`) |
| `--save-predictions` | write the predicted transcriptions of Mamba-AR to `<output-dir>/predictions/` |
| `--wandb`, `--wandb-project` | log to Weights & Biases (off by default) |
| `--max-epochs` | stop after N epochs (debugging) |
| `--max-training-time` | stop training after this many seconds, then evaluate (the config's limit otherwise) |
| `--init-checkpoint` | start training from the weights of this checkpoint (fresh optimizer) instead of `--pretrained-encoder` |
| `--run-name` | name of the run in the logs and in Weights & Biases (default: the config name) |
| `--set KEY=VALUE` | override one setting of the config, e.g. `--set training_params.optimizers.all.args.lr=5e-5` (repeatable) |
| `--test-batch-size` | override the evaluation batch size of the config |

### Inference

`predict.py` transcribes one or several line images with a Mamba-CTC or Mamba-NAR checkpoint, without any dataset:

```bash
python predict.py --model ctc --script antiqua --checkpoint checkpoints/mamba_ctc_antiqua/best.pt line1.png line2.png
```

or from Python:

```python
from PIL import Image
from predict import load_recognizer

recognizer = load_recognizer("nar", "fraktur", "checkpoints/mamba_nar_fraktur/best.pt")
print(recognizer.transcribe(Image.open("line.png")))
```

Images are prepared as at evaluation time (RGB, normalised with the statistics of `norm_stats.json`, padded to the
minimum size of the config). The models run on a GPU; with `--device cpu` the Mamba layers use their plain-PyTorch
reference implementation, which gives the same output but is much slower.

### Experiments

| Config | Model | Data | Notes |
|---|---|---|---|
| `mamba_ar_antiqua` | Mamba-AR | Antiqua lines | 10% synthetic, batch size 4 |
| `mamba_ar_fraktur` | Mamba-AR | Fraktur lines | 10% synthetic, batch size 4 |
| `mamba_ar_paragraph_1_10` | Mamba-AR | paragraphs, 1 to 10 lines | 70% synthetic paragraphs, batch size 1, up to 1,000 characters |
| `mamba_nar_antiqua` | Mamba-NAR | Antiqua lines | 10% synthetic, 500 query slots |
| `mamba_nar_fraktur` | Mamba-NAR | Fraktur lines | 10% synthetic, 500 query slots |
| `mamba_ctc_antiqua` | Mamba-CTC | Antiqua lines | 10% synthetic, batch size 4, curriculum dropout |
| `mamba_ctc_fraktur` | Mamba-CTC | Fraktur lines | 10% synthetic, batch size 4, curriculum dropout |

A config is a few lines: it combines the shared `configs/base.py`, a dataset (`configs/datasets/`, with its charset) and a
model (`configs/models/`). To define a new experiment, copy the closest one and change what differs.

Experiments that use synthetic samples read a text corpus (`--synthetic-text`, one sentence per line) and render it with
the TrueType fonts found in `--fonts-dir` (default `Fonts/`). Neither the corpus nor the fonts are included; the paper
uses French Wikipedia sentences.

### Synthetic datasets

```
python tools/generate_synthetic.py --type lines --dataset bnl_paragraph_1_10 --name bnl_synthetic_lines
python tools/generate_synthetic.py --type paragraphs --dataset bnl_paragraph_1_10 --name bnl_synthetic_paragraphs --lines 15
```

This renders the texts of an existing dataset with random fonts and writes a new dataset (images and `labels.pkl`) next to
it, inside `--data-root`. `--dataset` selects the source and its charset; `--fonts-dir` the fonts (every `.ttf` that contains
all the characters of the charset is used). The output matches, image for image, the generators used for the paper.

## Notes on the splits

The configs evaluate on `test` by default, which is the evaluation set of the paper for every dataset. The code selects
the best epoch on `valid` during training.

## Citation

If you use this code or the data, please cite:

```bibtex
@inproceedings{agbetimessan2026benchmark,
  author    = {Agbeti-Messan, Merveilles and Paquet, Thierry and Chatelain, Cl{\'e}ment and Tranouez, Pierrick and Nicolas, St{\'e}phane},
  editor    = {Fink, Gernot A. and Forn{\'e}s, Alicia and Kise, Koichi and Lopresti, Daniel},
  title     = {A Benchmark of State-Space Models vs. Transformers and {BiLSTM}-Based Models for Historical Newspaper {OCR}},
  booktitle = {Document Analysis and Recognition -- {ICDAR} 2026},
  year      = {2027},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {663--680},
  isbn      = {978-3-032-36023-6},
  doi       = {10.1007/978-3-032-36023-6_38}
}
```

## License

- The code written for this project is released under the **Apache License 2.0** (see `LICENSE`).
- The files adapted from the DAN codebase keep their **CeCILL-C** license (see `LICENSE-CECILL-C.md`). They are listed in
  `NOTICE` and carry their original header.
- The Mamba blocks in `models/mamba_models.py` are adapted from the [Mamba](https://github.com/state-spaces/mamba)
  code (Apache License 2.0).
- The datasets are distributed on Zenodo under **CC BY 4.0**, separately from this repository.

## Acknowledgements

This work builds on the code of [DAN](https://github.com/FactoDeepLearning/DAN) (D. Coquenet, C. Chatelain, T. Paquet)
and on [Mamba](https://github.com/state-spaces/mamba) (A. Gu, T. Dao). The historical newspapers come from the
Bibliothèque nationale du Luxembourg.
