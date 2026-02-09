import os
import shutil
import random
from tqdm import tqdm
import argparse
import glob
import pandas as pd

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Sample and copy folders from source to destination, with optional CSV label filtering.")
parser.add_argument('--src', required=True, help='Source base directory (e.g., "fold1")')
parser.add_argument('--dst', required=True, help='Destination base directory (e.g., "sampled")')
parser.add_argument('--csv_input', help='Input CSV path for label filtering (e.g., "../tile_label_new.csv")')
args = parser.parse_args()

base = args.src
dst_base = args.dst

# You can use these to toggle which splits/categories to include
splits = ["train", "validation"]
categories = ["0_normal", "1_tumor"]

for sp in splits:
    for cat in categories:
        # Set seed for reproducibility
        RANDOM_SEED = 42
        random.seed(RANDOM_SEED)
        src_path = os.path.join(base, sp, cat)
        dst_path = os.path.join(dst_base, "fold1_50", sp, cat)
        os.makedirs(dst_path, exist_ok=True)
        # Get all folder names in the source directory
        all_folders = [f for f in os.listdir(src_path) if os.path.isdir(os.path.join(src_path, f))]
        # Sort for consistency (optional but recommended)
        all_folders.sort()
        # Sample with fixed randomness
        sample_count = round(len(all_folders) * 0.373/2)
        sampled_folders = random.sample(all_folders, sample_count)
        # Copy each sampled folder to the destination with tqdm
        for folder in tqdm(sampled_folders, desc=f"Copying {sp}/{cat}", unit="folder"):
            full_src = os.path.join(src_path, folder)
            full_dst = os.path.join(dst_path, folder)
            shutil.copytree(full_src, full_dst)
        print(f'Picked {sample_count}/{len(all_folders)} for {sp}, {cat}')

# Copy the entire 'test' split for each category (no sampling)
test_split = "test"
for cat in categories:
    src_path = os.path.join(base, test_split, cat)
    dst_path = os.path.join(dst_base, "fold1_50", test_split, cat)
    os.makedirs(dst_path, exist_ok=True)
    # Get all folder names in the source test directory
    all_folders = [f for f in os.listdir(src_path) if os.path.isdir(os.path.join(src_path, f))]
    # Copy all folders with tqdm
    for folder in tqdm(all_folders, desc=f"Copying {test_split}/{cat} (full)", unit="folder"):
        full_src = os.path.join(src_path, folder)
        full_dst = os.path.join(dst_path, folder)
        shutil.copytree(full_src, full_dst)
    print(f'Copied all {len(all_folders)} folders for {test_split}, {cat}')

# Optional: Filter CSV labels based on sampled images (including full test)
if args.csv_input:
    # Step 1: Build the set of valid paths
    sampled_dir = os.path.join(dst_base, 'fold1_50')
    image_paths = glob.glob(os.path.join(sampled_dir, '*', '*', '*', '*'))
    path_set = set()
    for path in image_paths:
        parts = path.split(os.sep)
        if len(parts) >= 4:
            class_name = parts[-3]
            bag_name = parts[-2]
            image_name = parts[-1]
            relative_path = os.path.join(class_name, bag_name, image_name)
            path_set.add(relative_path)
    print(f"Number of unique paths: {len(path_set)}")

    # Step 2: Read the CSV
    df = pd.read_csv(args.csv_input)
    print(f"Original DF length: {len(df)}")

    # Step 3: Filter rows
    filtered_df = df[df['slide_name'].isin(path_set)]
    print(f"Filtered DF length: {len(filtered_df)}")

    # Display head (similar to Jupyter)
    print(filtered_df.head())

    # Save the filtered DF inside the destination (beside train/validation/test folders)
    csv_output_path = os.path.join(dst_base, "fold1_50", "tile_label_new.csv")
    filtered_df.to_csv(csv_output_path, index=False)
    print(f"Filtered CSV saved to: {csv_output_path}")
else:
    print("Skipping CSV filtering (no --csv_input provided)")