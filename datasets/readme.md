Here is the process for splitting each dataset. For each dataset, execute the provided commands **within its respective directory**.

# CAMELYON16
To organize the data, run the following command:
```bash
python train_validation_test_splitter_camelyon.py
```
This will structure the dataset into the following format:
```
datasets/camelyon16/single/fold1/{train, validation, test}/{0_normal, 1_tumor}
```
To subsample CAMELYON16, execute:
```bash
python subsampler.py --src <base_dir> --dst <target_base_dir> --csv_input <path to tile_label.csv>
```
Here, `<base_dir>` refers to the directory where the train/test/validation folders exist (for example, `datasets/camelyon16/single/fold1` in this case). After successfully creating the new subsampled dataset, you may delete the original large CAMELYON16 dataset.

# CAMELYON17
First, generate the folds by running the following command, which will create them in a stratified format:
```bash
python fold_generator.py --stratified 1 --train_ratio 0.6 --valid_ratio 0.2 --test_ratio 0.2 --random_state 42
```
Next, organize the dataset into train/test/validation folders by executing:
```bash
python fold_pack.py \
    --fold_dir stratified_60_20_20_rand42 \
    --fold_number 0 \
    --base_path clam/no_otsu/patches/ \
    --target_dir clam/no_otsu/patches/ \
    --patching clam
```
You may modify the paths according to your folder structure.

# TCGA  
To clean up unnecessary files, run:
```bash
python cleaner.py --dir1 ./clam/level_1/sp/luad/patches --dir2 ./clam/level_1/sp/lusc/
```
If you would like to train DINO, execute the following command to separate the train/test/validation splits, which will conveniently provide the train split for DINO. If you prefer, you can use the provided weights/embeddings and skip this part.
```bash
python splitter.py
```

# SICAP-MIL
We utilized the same data but transformed each 512x512 patch into four 256x256 patches to avoid information loss. After downloading this data, you can simply run:
```bash
python expand_sicap.py --input-root SICAP --output-root SICAP-extended
```

# MIL Datasets
To load and process each MIL dataset in a format compatible with our framework, execute the following command:
```bash
cd datasets/mil_dataset
# python mil_cross_validation.py --dataset [Musk1, Musk2, Elephant] --num_folds [10] --train_valid_ratio [0.2]
python mil_cross_validation.py --dataset Musk1
```