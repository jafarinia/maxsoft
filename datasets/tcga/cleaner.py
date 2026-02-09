# python cleaner.py --dir1 ./clam/level_1/sp/luad/patches --dir2 ./clam/level_1/sp/lusc/


# delete_h5.py
import argparse
from pathlib import Path

def delete_h5_in_dir(d: Path) -> int:
    count = 0
    for p in d.rglob("*.h5"):
        print(f"Deleting {p}")
        p.unlink()
        count += 1
    return count

def main():
    parser = argparse.ArgumentParser(description="Remove all .h5 files recursively under two directories.")
    parser.add_argument("--dir1", help="First directory")
    parser.add_argument("--dir2", help="Second directory")
    args = parser.parse_args()

    total = 0
    for d in (Path(args.dir1), Path(args.dir2)):
        if not d.is_dir():
            print(f"Skip (not a directory): {d}")
            continue
        total += delete_h5_in_dir(d)

    print(f"Deleted {total} .h5 file(s).")

if __name__ == "__main__":
    main()