# CAMELYON16
For preparing the CAMELYON16 dataset, we adhere to the methodology outlined in [Snuffy](https://github.com/jafarinia/snuffy). Begin by executing the following command in this directory for patching:

```bash
python deepzoom_tiler_camelyon16.py
```

The source data should be organized in the following structure:

```
../datasets/camelyon16/{0_normal, 1_tumor}/
```

The output will be generated in:

```
../datasets/camelyon16/single/{0_normal, 1_tumor}/{slide_name}
```

---

# CAMELYON17
To patch CAMELYON17 slides, please use the following command:

```bash
mkdir -p ../datasets/camelyon17/clam/no_otsu
python create_patches.py --source <data source>/CAMELYON17/images/ --save_dir ../datasets/camelyon17/clam/no_otsu --patch_level 1 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75 --dataset camelyon17
```

This command will produce the following directory structure:

```
clam/no_otsu/
            masks/...
            patches/...
            stiches/...
            config.yaml
            process_list_autogen.csv
```

---

# TCGA
## TCGA Level 1 LUAD
To process the TCGA Level 1 LUAD dataset, execute the following commands:

```bash
mkdir -p /app/Research/datasets/tcga/clam/level_1/sp/0_luad
python create_patches.py --source <data source>/tcga/luad/flat --save_dir ../datasets/tcga/clam/level_1/sp/0_luad --patch_level 1 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75
```

## TCGA Level 1 LUSC
To process the TCGA Level 1 LUSC dataset, run:

```bash
mkdir -p ../datasets/tcga/clam/level_1/sp/1_lusc
python create_patches.py --source <data source>/tcga/lusc/flat --save_dir ../datasets/tcga/clam/level_1/sp/1_lusc --patch_level 1 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75
```

---

# SICAP-MIL
Currently, no actions are required for SICAP at this stage.



