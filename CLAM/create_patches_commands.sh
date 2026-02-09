# patch_level=0

# Level 0 with fp disabled and jpeg disabled, will result in a ~130 GB folder
#   FP USE_OTSU = False
mkdir -p /app/Research/datasets/camelyon17/clam/level_0/fp/no_otsu
python create_patches_fp.py --source /external_hd/CAMELYON17/images/ --save_dir /app/Research/datasets/camelyon17/clam/level_0/fp/no_otsu --patch_level 0 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch

#   FP  USE_OTSU = True
mkdir -p /app/Research/datasets/camelyon17/clam/level_0/fp/otsu
python create_patches_fp.py --source /external_hd/CAMELYON17/images/ --save_dir /app/Research/datasets/camelyon17/clam/level_0/fp/otsu --patch_level 0 --patch_size 256 --preset bwh_biopsy_otsu.csv --seg --patch --stitch


# patch_level=1

#   SP USE_OTSU = False STHRESH=15
## this is our setup!!!!
mkdir -p /app/Research/datasets/camelyon17/clam/no_otsu
python create_patches.py --source /external_hd/CAMELYON17/images/ --save_dir /app/Research/datasets/camelyon17/clam/no_otsu --patch_level 1 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75 --dataset camelyon17

#   SP  USE_OTSU = False STHRESH=5
mkdir -p /app/Research/datasets/camelyon17/clam/no_otsu_sthresh5
python create_patches.py --source /external_hd/CAMELYON17/images/ --save_dir /app/Research/datasets/camelyon17/clam/no_otsu_sthresh5 --patch_level 1 --patch_size 256 --preset bwh_biopsy_sthresh5.csv --seg --patch --stitch --jpeg_quality 75 --dataset camelyon17


#   SP  USE_OTSU = True
mkdir -p /app/Research/datasets/camelyon17/clam/level_1/sp/otsu
python create_patches.py --source /external_hd/CAMELYON17/images/ --save_dir /app/Research/datasets/camelyon17/clam/level_1/sp/otsu --patch_level 1 --patch_size 256 --preset bwh_biopsy_otsu.csv --seg --patch --stitch --jpeg_quality 75

# TEST
rm -r tmp
mkdir tmp
python create_patches.py --source /external_hd/CAMELYON17/images/ --save_dir ./tmp --patch_level 1 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75 --dataset camelyon17

# Bach Dataset
#   OLD (This was used for the PixMix Pathology Mixing set, hence it doesn't handle patch labels)
mkdir -p /app/Research/datasets/bach/clam/bwh_biopsy_preset
python create_patches.py --source /raw_date/hdd1/datasets/bach/WSI/images --save_dir /app/Research/datasets/bach/clam/bwh_biopsy_preset --patch_level 1 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75

#   Level 0
mkdir -p /app/Research/datasets/bach/clam/bwh_biopsy_preset_level0
python create_patches.py --source /raw_date/hdd1/datasets/bach/WSI/images --save_dir /app/Research/datasets/bach/clam/bwh_biopsy_preset_level0 --patch_level 0 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75 --dataset bach

#   Level 1
mkdir -p /app/Research/datasets/bach/clam/bwh_biopsy_preset_level1
python create_patches.py --source /raw_date/hdd1/datasets/bach/WSI/images --save_dir /app/Research/datasets/bach/clam/bwh_biopsy_preset_level1 --patch_level 1 --patch_size 256 --preset bwh_biopsy.csv --seg --patch --stitch --jpeg_quality 75 --dataset bach

# TCGA Level 1 LUAD
mkdir -p /app/Research/datasets/tcga/clam/level_1/sp/luad
python create_patches.py --source /raw_date/hdd1/datasets/tcga/luad/flat --save_dir /app/Research/datasets/tcga/clam/level_1/sp/luad --patch_level 1 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75

# TCGA Level 1 LUSC
mkdir -p /app/Research/datasets/tcga/clam/level_1/sp/lusc
python create_patches.py --source /raw_date/hdd1/datasets/tcga/lusc/flat --save_dir /app/Research/datasets/tcga/clam/level_1/sp/lusc --patch_level 1 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75

# TCGA 20x LUAD
mkdir -p /app/Research/datasets/tcga/clam/20x/sp/luad
python create_patches.py --source /raw_date/hdd1/datasets/tcga/luad/flat --save_dir /app/Research/datasets/tcga/clam/20x/sp/luad --patch_level 0 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75 --custom_downsample 2

# TCGA 20x LUSC
mkdir -p /app/Research/datasets/tcga/clam/20x/sp/lusc
python create_patches.py --source /raw_date/hdd1/datasets/tcga/lusc/flat --save_dir /app/Research/datasets/tcga/clam/20x/sp/lusc --patch_level 0 --patch_size 256 --preset tcga.csv --seg --patch --stitch --jpeg_quality 75 --custom_downsample 2

# TCGA Level 0 LUAD
mkdir -p /app/Research/datasets/tcga/clam/level_0/fp/luad
python create_patches_fp.py --source /raw_date/hdd1/datasets/tcga/luad/flat --save_dir /app/Research/datasets/tcga/clam/level_0/fp/luad --patch_level 0 --patch_size 256 --preset tcga.csv --seg --patch --stitch

# TCGA Level 0 LUSC
mkdir -p /app/Research/datasets/tcga/clam/level_0/fp/lusc
python create_patches_fp.py --source /raw_date/hdd1/datasets/tcga/lusc/flat --save_dir /app/Research/datasets/tcga/clam/level_0/fp/lusc --patch_level 0 --patch_size 256 --preset tcga.csv --seg --patch --stitch
