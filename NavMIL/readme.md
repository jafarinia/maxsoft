# Computing Embeddings and Running the MIL Model
This section provides a comprehensive explanation on how to extract features from patches, followed by instructions on training the MIL model using these embeddings.

## Compute Embeddings for MIL Training
To run the DINO domain without SSL pre-training, you can utilize the final weights in the main readme. Be sure to modify the path for `--weights` in the arguments or the YAML configuration to point to your specific address.

## Compute Features
To generate embeddings for each dataset and encoder, run the following command:
```bash
python compute_feats.py --config ./config/<dataset>/<encoder_config>
```
For example:
```bash
python compute_feats.py --config ./config/cm17/dino_domain.yaml
```

## Compute Features with Augmentations on Patches
To compute the augmented version, run the following commands for each dataset.

### CAMELYON16:
```bash
python compute_feats.py \
   --dataset camelyon16 \
   --fold fold1_50 \
   --bags_path sampled \
   --fold_name fold1 \
   --embedder=DINO \
   --num_classes=2048 \
   --backbone=vit_small \
   --weights=../../dino/out_cm16_subset_50/checkpoint0099.pth  \
   --version_name=dino_scratch \
   --imagenet_normalize 1 \
   --aug <choose from choices of --aug in argument parser>
```

### CAMELYON17:
```bash
python compute_feats.py \
  --bags_path clam/no_otsu/patches/ \
  --dataset camelyon17 \
  --embedder=DINO \
  --fold fold_0 \
  --fold_name stratified_60_20_20_rand42 \
  --num_classes=2048 \
  --backbone=vit_small \
  --weights=../../dino/out_clam_no_otsu_stratified/checkpoint0099.pth \
  --version_name=dino_scratch \
  --imagenet_normalize 1 \
  --aug <choose from choices of --aug in argument parser>
```

### TCGA:
```bash
python compute_feats.py \
   --dataset tcga \
   --fold fold_0 \
   --embedder=DINO \
   --num_classes=2048 \
   --backbone=vit_small \
   --weights=../../dino/out_tcga_fold_0/checkpoint0099.pth  \
   --version_name=dino_scratch \
   --imagenet_normalize 1 \
   --aug <choose from choices of --aug in argument parser>
```

### SICAP:
```bash
python compute_feats.py \
  --dataset sicap-mil \
  --fold SICAP-extended \
  --embedder=DINO \
  --num_classes=2048 \
  --backbone=vit_small \
  --weights=/app/Research/dino/out_sicapmil_800epoch_paper/checkpoint0799.pth \
  --version_name=dino_sicap_800e_paper \
  --imagenet_normalize 1 \
  --aug <choose from choices of --aug in argument parser>
```

-------------------------------

## MIL
### Running Each Dataset & Encoder
To run MaxSoft on each dataset and encoder, execute the following command:
```bash
bash config/<dataset>/<embedder>.sh
```
For example, to run MaxSoft on CAMELYON17 with the DINO domain, simply run:
```bash
bash config/cm17/domain.sh
```

### Running Augmentations
Again, select the dataset and augmentation approach, then run:
```bash
bash config/<dataset>/<augmentation_method>.sh
```
Note that this procedure requires multiple augmented embeddings to function correctly.


## MIL datasets
Select the dataset from ['musk1', 'musk2', 'elephant', 'fox', 'tiger'] and run the following command.

```bash
python train.py \
  --arch=inverted-softmax-pooling \
  --dataset=musk1 \
  --cv_num_folds 10 \
  --cv_valid_ratio 0.2 \
  --cv_current_fold 1
```