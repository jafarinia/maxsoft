import argparse
import shutil
from pathlib import Path
import pandas as pd

EXCLUDE_SLIDE_ID = "18B0017240L"
SHEET_NAME = "Sheet1"

def load_xlsx(path, sheet=None):
    return pd.read_excel(path, sheet_name=sheet, engine="openpyxl")

def normalize_partition(p):
    p = str(p).strip().lower()
    if p in ("val", "valid", "validation"):
        return "validation"
    if p in ("train", "test"):
        return p
    return p

def distribute_slide_images_to_bags(df, src_dir, base_out, slide_col="slide_name", partition_col="Partition", exts=(".jpg",), overwrite=False):
    src_dir = Path(src_dir)
    base_out = Path(base_out)
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")
    if slide_col not in df.columns:
        raise KeyError(f"Column '{slide_col}' not found in dataframe.")
    if partition_col not in df.columns:
        raise KeyError(f"Column '{partition_col}' not found in dataframe.")
    df2 = df[df[slide_col] != EXCLUDE_SLIDE_ID].copy()
    slide_to_part = {}
    for slide_id, sub in df2.groupby(slide_col):
        parts = {normalize_partition(p) for p in sub[partition_col].dropna().tolist()}
        parts = {p for p in parts if p}
        if not parts:
            continue
        slide_to_part[slide_id] = sorted(parts)[0]
    moved_count = 0
    missing = []
    per_slide_counts = {}
    exts_lc = tuple(e.lower() for e in exts)
    for slide_id, part in slide_to_part.items():
        matches = [p for p in src_dir.glob(f"{slide_id}_*") if p.is_file() and p.suffix.lower() in exts_lc]
        if not matches:
            missing.append(slide_id)
            continue
        dest_dir = base_out / part / slide_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        slide_moved = 0
        for src in matches:
            dst = dest_dir / src.name
            if dst.exists() and not overwrite:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            slide_moved += 1
            moved_count += 1
        per_slide_counts[slide_id] = slide_moved
    return {
        "moved_files": moved_count,
        "slides_processed": len(slide_to_part),
        "slides_missing": missing,
        "per_slide_counts": per_slide_counts,
    }

def main():
    parser = argparse.ArgumentParser(description="Read metadata from base_path/dataframes/gt_global_slides.xlsx, save filtered slide_labels.csv next to this script, and move flat patches from base_path/patches into SICAP/train|test|validation/<slide_id>/images next to this script.")
    parser.add_argument("--base-path", required=True, help="Base path containing 'dataframes/gt_global_slides.xlsx' and 'patches/'.")
    parser.add_argument("--exts", default=".jpg", help="Comma-separated list of allowed image extensions (e.g., .jpg,.png). Default: .jpg")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite files at the destination if they already exist.")
    args = parser.parse_args()

    try:
        script_dir = Path(__file__).resolve().parent
    except NameError:
        script_dir = Path.cwd()

    base_path = Path(args.base_path)
    xlsx_path = base_path / "dataframes" / "gt_global_slides.xlsx"
    patches_dir = base_path / "patches"
    slide_csv_out = script_dir / "../datasets/sicap-mil/slide_labels.csv"
    sicap_out = script_dir/ "../datasets/sicap-mil/SICAP"

    if not xlsx_path.exists():
        raise FileNotFoundError(f"Excel file not found: {xlsx_path}")
    if not patches_dir.exists():
        raise FileNotFoundError(f"Patches directory not found: {patches_dir}")

    df = load_xlsx(xlsx_path, sheet=SHEET_NAME)
    if "slide_name" not in df.columns or "Partition" not in df.columns:
        raise KeyError("Excel must contain 'slide_name' and 'Partition' columns.")

    df_filtered = df[df["slide_name"] != EXCLUDE_SLIDE_ID].copy()
    slide_csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_filtered.to_csv(slide_csv_out, index=False)

    exts_str = args.exts
    exts = tuple(e if e.startswith(".") else f".{e}" for e in [s.strip().lower() for s in exts_str.split(",") if s.strip()])

    sicap_out.mkdir(parents=True, exist_ok=True)
    summary = distribute_slide_images_to_bags(
        df=df_filtered,
        src_dir=patches_dir,
        base_out=sicap_out,
        slide_col="slide_name",
        partition_col="Partition",
        exts=exts,
        overwrite=args.overwrite,
    )
    # print(summary)

if __name__ == "__main__":
    main()