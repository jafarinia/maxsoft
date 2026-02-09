#!/usr/bin/env python3
"""
Split 512x512 images into four 256x256 patches (TL/TR/BL/BR) while mirroring
the original train/test/validation/bag directory structure.

Examples:
  python expand_sicap.py --input-root SICAP --output-root SICAP-extend --skip-existing
  python expand_sicap.py SICAP SICAP-extend
"""
import argparse
import os
from pathlib import Path
from PIL import Image, ImageOps

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

QUADS = {
    "TL": (0,   0,   256, 256),  # top-left
    "TR": (256, 0,   512, 256),  # top-right
    "BL": (0,   256, 256, 512),  # bottom-left
    "BR": (256, 256, 512, 512),  # bottom-right
}

def is_image_file(p: Path) -> bool:
    return p.suffix.lower() in ALLOWED_EXTS

def save_patch(img: Image.Image, box, out_path: Path):
    patch = img.crop(box)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ext = out_path.suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        if patch.mode in ("RGBA", "LA", "P"):
            patch = patch.convert("RGB")
        patch.save(out_path, quality=95, subsampling=0, optimize=True)
    elif ext in [".tif", ".tiff"]:
        patch.save(out_path, compression="tiff_deflate")
    else:
        patch.save(out_path)

def process_image(in_path: Path, in_root: Path, out_root: Path, skip_existing: bool):
    # Mirror directory structure under out_root
    rel_parent = in_path.parent.relative_to(in_root)
    out_dir = out_root / rel_parent

    # Open and normalize orientation
    with Image.open(in_path) as im_raw:
        img = ImageOps.exif_transpose(im_raw)

        w, h = img.size
        if (w, h) != (512, 512):
            raise ValueError(f"Image is not 512x512: {in_path} (got {w}x{h})")

        stem = in_path.stem
        ext = in_path.suffix  # keep original extension/case

        for tag, box in QUADS.items():
            out_name = f"{stem}_{tag}{ext}"
            out_path = out_dir / out_name
            if skip_existing and out_path.exists():
                continue
            save_patch(img, box, out_path)

def main():
    parser = argparse.ArgumentParser(
        description="Split 512x512 images into TL/TR/BL/BR 256x256 patches while mirroring directory structure."
    )
    parser.add_argument("paths", nargs="*", help="Positional: input_root output_root")
    parser.add_argument("--input_root", "--input-root", dest="input_root",
                        help="Path to dataset root (containing train/test/validation)")
    parser.add_argument("--output_root", "--output-root", dest="output_root",
                        help="Path to output dataset root (will mirror structure)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip writing a patch if the output file already exists")
    args = parser.parse_args()

    # Resolve inputs from either positionals or options
    input_root = args.input_root
    output_root = args.output_root
    if len(args.paths) >= 1 and not input_root:
        input_root = args.paths[0]
    if len(args.paths) >= 2 and not output_root:
        output_root = args.paths[1]

    if not input_root or not output_root:
        parser.error("Provide input and output roots either positionally or with --input_root/--output_root.")

    in_root = Path(input_root).resolve()
    out_root = Path(output_root).resolve()

    if not in_root.exists():
        raise SystemExit(f"Input path does not exist: {in_root}")

    count_files = 0
    for root, _, files in os.walk(in_root):
        for fname in files:
            in_path = Path(root) / fname
            if not is_image_file(in_path):
                continue
            process_image(in_path, in_root, out_root, args.skip_existing)
            count_files += 1

    print(f"Done. Processed {count_files} source images into 4x patches each.")

if __name__ == "__main__":
    main()