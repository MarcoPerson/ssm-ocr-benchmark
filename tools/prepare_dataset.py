#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""
Convert a dataset archive of the BnL OCR datasets (Zenodo) into the folder layout read by the code.

Archive layout (one of bnl_lines_antiqua.zip, bnl_lines_fraktur.zip, bnl_1_10_lines.zip, bnl_paragraph_full.zip):

    images/{train,valid,test}/<name>.png
    labels/{train,valid,test}/<name>.txt      UTF-8, one transcription per image, same basename

Output layout (--dst):

    <dst>/{train,valid,test}/<name>.png
    <dst>/labels.pkl                          {"ground_truth": {split: {image name: {"text": transcription}}}, "charset": [...]}

Usage:
    python tools/prepare_dataset.py --src bnl_lines_antiqua.zip --dst data/formatted/bnl_lines_antiqua
    python tools/prepare_dataset.py --src path/to/extracted/folder --dst data/formatted/bnl_lines_antiqua --link
"""
import argparse
import os
import pickle
import posixpath
import shutil
import sys
import zipfile

SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


class FolderSource:
    def __init__(self, root):
        self.root = root

    def list(self, kind, split):
        folder = os.path.join(self.root, kind, split)
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def read_text(self, split, stem):
        with open(os.path.join(self.root, "labels", split, stem + ".txt"), encoding="utf-8") as f:
            return f.read()

    def copy_image(self, split, name, dst, link):
        src = os.path.abspath(os.path.join(self.root, "images", split, name))
        if link:
            os.symlink(src, dst)
        else:
            shutil.copy2(src, dst)


class ZipSource:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        names = self.zip.namelist()
        marker = next((n for n in names if "images/" in n), None)
        if marker is None:
            raise SystemExit("no images/ folder found in the archive")
        self.prefix = marker[:marker.index("images/")]

    def list(self, kind, split):
        base = f"{self.prefix}{kind}/{split}/"
        return sorted(posixpath.basename(n) for n in self.zip.namelist() if n.startswith(base) and not n.endswith("/"))

    def read_text(self, split, stem):
        return self.zip.read(f"{self.prefix}labels/{split}/{stem}.txt").decode("utf-8")

    def copy_image(self, split, name, dst, link):
        with self.zip.open(f"{self.prefix}images/{split}/{name}") as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out)


def clean_text(text):
    # label files may end with a line break that is not part of the transcription
    return text[:-1] if text.endswith("\n") else text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="the .zip archive, or the folder it was extracted to")
    parser.add_argument("--dst", required=True, help="output folder, e.g. data/formatted/bnl_lines_antiqua")
    parser.add_argument("--link", action="store_true", help="symlink the images instead of copying them (extracted folder only)")
    args = parser.parse_args()

    if args.src.endswith(".zip"):
        if args.link:
            sys.exit("--link needs an extracted folder, not a .zip")
        source = ZipSource(args.src)
    else:
        source = FolderSource(args.src)

    ground_truth, charset = {}, set()
    for split in SPLITS:
        images = [n for n in source.list("images", split) if n.lower().endswith(IMAGE_EXTENSIONS)]
        if not images:
            sys.exit(f"no image found for split '{split}'")
        os.makedirs(os.path.join(args.dst, split), exist_ok=True)
        ground_truth[split] = {}
        for name in images:
            stem = os.path.splitext(name)[0]
            text = clean_text(source.read_text(split, stem))
            ground_truth[split][name] = {"text": text}
            charset.update(text)
            target = os.path.join(args.dst, split, name)
            if os.path.lexists(target):
                os.remove(target)
            source.copy_image(split, name, target, args.link)
        print(f"{split}: {len(images)} images")

    with open(os.path.join(args.dst, "labels.pkl"), "wb") as f:
        pickle.dump({"ground_truth": ground_truth, "charset": sorted(charset)}, f)
    print(f"wrote {os.path.join(args.dst, 'labels.pkl')} ({len(charset)} distinct characters)")


if __name__ == "__main__":
    main()
