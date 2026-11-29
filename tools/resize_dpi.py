#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
resize_dpi.py — Resize d'images d'une résolution DPI à une autre (ex: 300 -> 150).

Exemples:
    python resize_dpi.py -f image.png -o out.png
    python resize_dpi.py -d test/ -o test_result/
    python resize_dpi.py -d test/ -o test_result/ --target-dpi 150 -t lanczos
    python resize_dpi.py -f image.png -o out.png --source-dpi 300 --target-dpi 150
"""

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow requis : pip install Pillow")


# Filtres de rééchantillonnage disponibles
FILTERS = {
    "nearest":  Image.Resampling.NEAREST,
    "box":      Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming":  Image.Resampling.HAMMING,
    "bicubic":  Image.Resampling.BICUBIC,
    "lanczos":  Image.Resampling.LANCZOS,
}

VALID_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp", ".gif"}


# --- couleurs terminal -------------------------------------------------------
class C:
    B = "\033[1m"; G = "\033[92m"; Y = "\033[93m"; CY = "\033[96m"
    R = "\033[91m"; DIM = "\033[2m"; END = "\033[0m"


def human_size(n):
    for unit in ("o", "Ko", "Mo", "Go"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}To"


def collect_images(path: Path):
    """Retourne la liste des images à traiter."""
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir()
                  if p.is_file() and p.suffix.lower() in VALID_EXT)


def resize_one(src: Path, dst: Path, source_dpi, target_dpi, ratio, resample):
    """Resize une image. Retourne un dict d'infos ou None si erreur."""
    with Image.open(src) as im:
        orig_w, orig_h = im.size

        # DPI réel de l'image si présent dans les métadonnées
        img_dpi = im.info.get("dpi")
        eff_source = source_dpi or (img_dpi[0] if img_dpi else None)

        # Calcul du ratio
        if ratio is not None:
            r = ratio
            eff_source = eff_source or "?"
        else:
            base = eff_source if isinstance(eff_source, (int, float)) else 300
            r = target_dpi / base

        new_w = max(1, round(orig_w * r))
        new_h = max(1, round(orig_h * r))

        resized = im.resize((new_w, new_h), resample=resample)

        dst.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {}
        # On écrit le nouveau DPI dans les métadonnées
        if target_dpi:
            save_kwargs["dpi"] = (target_dpi, target_dpi)
        resized.save(dst, **save_kwargs)

        return {
            "name": src.name,
            "orig_size": (orig_w, orig_h),
            "new_size": (new_w, new_h),
            "img_dpi": img_dpi,
            "ratio": r,
            "bytes_in": src.stat().st_size,
            "bytes_out": dst.stat().st_size,
        }


def main():
    ap = argparse.ArgumentParser(
        description="Resize d'images d'un DPI à un autre (300 -> 150 par défaut).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("-f", "--file", help="Image unique en entrée")
    g.add_argument("-d", "--dir", help="Dossier d'images en entrée")

    ap.add_argument("-o", "--output", required=True,
                    help="Image de sortie (-f) ou dossier de sortie (-d)")
    ap.add_argument("-t", "--transform", default="lanczos", choices=FILTERS.keys(),
                    help="Filtre de rééchantillonnage (défaut: lanczos)")
    ap.add_argument("--source-dpi", type=float, default=None,
                    help="DPI source (sinon lu dans l'image, sinon 300)")
    ap.add_argument("--target-dpi", type=float, default=150,
                    help="DPI cible (défaut: 150)")
    ap.add_argument("--ratio", type=float, default=None,
                    help="Force un ratio d'échelle direct (ignore les DPI)")

    args = ap.parse_args()
    resample = FILTERS[args.transform]

    in_path = Path(args.file or args.dir)
    if not in_path.exists():
        sys.exit(f"{C.R}Entrée introuvable : {in_path}{C.END}")

    is_dir = args.dir is not None
    images = collect_images(in_path)
    if not images:
        sys.exit(f"{C.R}Aucune image trouvée dans {in_path}{C.END}")

    out_path = Path(args.output)

    # --- Sondage de la première image pour l'en-tête -------------------------
    with Image.open(images[0]) as probe:
        probe_dpi = probe.info.get("dpi")
        probe_size = probe.size
    eff_source = args.source_dpi or (probe_dpi[0] if probe_dpi else 300)
    if args.ratio is not None:
        ratio_shown = args.ratio
    else:
        ratio_shown = args.target_dpi / eff_source

    # --- INFOS GLOBALES ------------------------------------------------------
    print(f"\n{C.B}{'='*52}{C.END}")
    print(f"{C.B}  RESIZE DPI{C.END}")
    print(f"{C.B}{'='*52}{C.END}")
    print(f"  {C.CY}Mode{C.END}          : {'Dossier' if is_dir else 'Fichier unique'}")
    print(f"  {C.CY}Entrée{C.END}        : {in_path}")
    print(f"  {C.CY}Sortie{C.END}        : {out_path}")
    print(f"  {C.CY}Nb images{C.END}     : {len(images)}")
    print(f"  {C.CY}DPI source{C.END}    : {eff_source:g}"
          f"{'' if (args.source_dpi or probe_dpi) else f' {C.DIM}(défaut, non lu){C.END}'}")
    print(f"  {C.CY}DPI cible{C.END}     : {args.target_dpi:g}")
    print(f"  {C.CY}Ratio échelle{C.END} : {ratio_shown:.4f}  ({ratio_shown*100:.1f}%)")
    print(f"  {C.CY}Transform{C.END}     : {args.transform} "
          f"{C.DIM}({resample.name}){C.END}")
    ow, oh = probe_size
    print(f"  {C.CY}Exemple px{C.END}    : {ow}x{oh} -> "
          f"{max(1,round(ow*ratio_shown))}x{max(1,round(oh*ratio_shown))}")
    print(f"{C.B}{'='*52}{C.END}\n")

    # --- Traitement ----------------------------------------------------------
    ok = err = 0
    tot_in = tot_out = 0
    for i, src in enumerate(images, 1):
        if is_dir:
            dst = out_path / src.name
        else:
            dst = out_path

        try:
            info = resize_one(src, dst, args.source_dpi, args.target_dpi,
                              args.ratio, resample)
            ok += 1
            tot_in += info["bytes_in"]
            tot_out += info["bytes_out"]
            if not is_dir or len(images) <= 20:
                print(f"  {C.G}✓{C.END} {info['name']}  "
                      f"{info['orig_size'][0]}x{info['orig_size'][1]} -> "
                      f"{info['new_size'][0]}x{info['new_size'][1]}  "
                      f"{C.DIM}{human_size(info['bytes_in'])} -> "
                      f"{human_size(info['bytes_out'])}{C.END}")
            elif i % 100 == 0 or i == len(images):
                print(f"  {C.DIM}... {i}/{len(images)}{C.END}")
        except Exception as e:
            err += 1
            print(f"  {C.R}✗ {src.name} : {e}{C.END}")

    # --- Résumé --------------------------------------------------------------
    print(f"\n{C.B}{'='*52}{C.END}")
    print(f"  {C.G}Réussies{C.END} : {ok}    "
          f"{C.R if err else C.DIM}Échecs{C.END} : {err}")
    if tot_in:
        gain = (1 - tot_out / tot_in) * 100
        print(f"  Taille    : {human_size(tot_in)} -> {human_size(tot_out)}  "
              f"({C.G}-{gain:.1f}%{C.END})")
    print(f"{C.B}{'='*52}{C.END}\n")


if __name__ == "__main__":
    main()