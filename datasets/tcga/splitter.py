import argparse
import os
import shutil
import pandas as pd
from typing import Dict, Set, List


def clean_series(s: pd.Series) -> Set[str]:
    # Keep only the part before the first dot, drop NaNs/empty/'nan'
    s = s.astype("string").str.replace(r"\..*$", "", regex=True).dropna()
    return {x for x in s.tolist() if x and x.lower() != "nan"}


def read_ids_by_split(csv_path: str, splits: List[str]) -> Dict[str, Set[str]]:
    df = pd.read_csv(csv_path, dtype="string")
    return {col: clean_series(df[col]) if col in df.columns else set() for col in splits}


def transfer_dir_contents(src_dir: str, dst_dir: str, mode: str, overwrite: bool) -> int:
    """
    Merge contents of src_dir into dst_dir, skipping *.h5 files.
    Returns number of files transferred.
    """
    files_done = 0
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        if not os.path.exists(target_root):
            os.makedirs(target_root, exist_ok=True)
            print(f"  MKDIR  {target_root}")

        for f in files:
            if f.endswith(".h5"):
                # Silence by default; uncomment to print skips:
                # print(f"  SKIP   (h5) {os.path.join(root, f)}")
                continue

            src = os.path.join(root, f)
            dst = os.path.join(target_root, f)

            if os.path.exists(dst):
                if not overwrite:
                    print(f"  SKIP   (exists) {dst}")
                    continue
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                else:
                    os.remove(dst)
                print(f"  REPLC  {dst}")

            if mode == "copy":
                shutil.copy2(src, dst)
                print(f"  COPY   {src} -> {dst}")
            else:
                shutil.move(src, dst)
                print(f"  MOVE   {src} -> {dst}")
            files_done += 1
    return files_done


def process_split(
    ids: Set[str],
    src_base: str,
    src_dirs: List[str],
    dst_root_for_split: str,
    mode: str,
    overwrite: bool,
    dry_run: bool,
) -> int:
    processed_items = 0
    transferred_files = 0

    for rel in src_dirs:
        src_root = os.path.join(src_base, rel)
        print(f"Scanning: {src_root}")
        entries = os.listdir(src_root)

        for name in entries:
            base_id = name.split(".")[0]
            if base_id not in ids:
                continue

            full_src = os.path.join(src_root, name)
            dst_id_root = os.path.join(dst_root_for_split, rel, base_id)

            if os.path.isdir(full_src):
                if dry_run:
                    print(f"[DRY-RUN] {mode.upper()} DIR {full_src} -> {dst_id_root}")
                    processed_items += 1
                    continue

                os.makedirs(dst_id_root, exist_ok=True)
                print(f"\nID {base_id}: {full_src} -> {dst_id_root}")
                n = transfer_dir_contents(full_src, dst_id_root, mode, overwrite)
                print(f"  DONE   {n} file(s) {'copied' if mode=='copy' else 'moved'} for ID {base_id}")
                processed_items += 1
                transferred_files += n
            else:
                # Top-level files (including *.h5) are ignored
                # Uncomment to log:
                # print(f"SKIP (file): {full_src}")
                pass

    print(f"\nSplit summary: {processed_items} matched item(s), {transferred_files} file(s) transferred.")
    return processed_items


def main():
    parser = argparse.ArgumentParser(description="Organize slide folders by ID (prefix before first '.') from a fold CSV.")
    parser.add_argument("--csv", default="fold_0.csv", help="Path to the fold CSV (default: fold_0.csv).")
    parser.add_argument("--split", choices=["train", "validation", "test"],
                        help="Process only this split. Omit to process all splits.")
    parser.add_argument("--src-base", required=True, help="Base directory containing the source subdirectories.")
    parser.add_argument("--src-dirs", nargs="+", default=["1_lusc/patches", "0_luad/patches"],
                        help="Relative source subdirectories under --src-base.")
    parser.add_argument("--dst-base", required=True,
                        help="Destination base directory (split subfolders will be created here).")
    parser.add_argument("--mode", choices=["copy", "move"], default="copy",
                        help="Transfer mode: copy (default) or move (destructive for moved files).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination files.")
    parser.add_argument("--dry-run", action="store_true", help="List planned operations without performing them.")
    args = parser.parse_args()

    all_splits = ["train", "validation", "test"]
    splits_to_run = [args.split] if args.split else all_splits

    print(f"Reading CSV: {args.csv}")
    ids_map = read_ids_by_split(args.csv, splits_to_run)

    total_items = 0
    print(f"Mode: {args.mode} | Overwrite: {args.overwrite} | Dry-run: {args.dry_run}")
    print(f"Source base: {args.src_base}")
    print(f"Source dirs: {', '.join(args.src_dirs)}")
    print(f"Destination base: {args.dst_base}\n")

    for split in splits_to_run:
        split_ids = ids_map.get(split, set())
        print(f"=== Split: {split} | IDs: {len(split_ids)} ===")
        if not split_ids:
            print(f"No IDs found for split '{split}'. Skipping.\n")
            continue

        dst_root = os.path.join(args.dst_base, split)
        os.makedirs(dst_root, exist_ok=True)
        print(f"Writing into: {dst_root}")

        n_items = process_split(
            ids=split_ids,
            src_base=args.src_base,
            src_dirs=args.src_dirs,
            dst_root_for_split=dst_root,
            mode=args.mode,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        total_items += n_items
        print(f"=== End split: {split} ===\n")

    print(f"All done. Processed {total_items} matched item(s) across {', '.join(splits_to_run)}.")


if __name__ == "__main__":
    main()