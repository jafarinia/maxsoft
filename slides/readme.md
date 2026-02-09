Here are explanations on how to download each dataset.



# CAMELYON16
1. **List and Download Dataset**:
   Run the following commands to list and download the CAMELYON16 dataset:

   ```bash
   aws s3 ls --no-sign-request s3://camelyon-dataset/CAMELYON16/ --recursive
   aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/ raw_data/camelyon16 --recursive
   ```

2. **Directory Structure**: After downloading, your `raw_data/camelyon16` directory should look like this:

   ```bash
   -- camelyon16
       |-- README.md
       |-- annotations
       |-- background_tissue
       |-- checksums.md5
       |-- evaluation
       |-- images
       |-- license.txt
       |-- masks
       `-- pathology-tissue-background-segmentation.json
   ```

3. **Organize Files**:  
   Use the provided script to copy the necessary files into the `datasets/camelyon16` directory. If space is limited,
   modify the script to move files instead of copying them.

   ```bash
   python move_camelyon16_tifs.py
   ```

4. **Final Directory Structure**:

   ```bash
   datasets/camelyon16
   |-- annotations
   |   |-- test_001.xml
   |   |-- tumor_001.xml
   |   |-- ...
   |-- masks
   |   |-- normal_001_mask.tif
   |   |-- test_001_mask.tif
   |   |-- tumor_001_mask.tif
   |   |-- ...
   |-- 0_normal
   |   |-- normal_004.tif
   |   |-- test_018.tif
   |   |-- ...
   |-- 1_tumor
   |   |-- test_046.tif
   |   |-- tumor_075.tif
   |   |-- ...
   |-- reference.csv
   |-- n_shot_dataset_maker.py
   |-- train_validation_test_reverse_camelyon.py
   `-- train_validation_test_splitter_camelyon.py
   ```

# CAMELYON17
0. **Annotated + Normal WSIs list is in `annotated_wsi_list.csv`**

1. **List and Download Dataset**

```bash
# Sanity-check what’s on S3
aws s3 ls --no-sign-request s3://camelyon-dataset/CAMELYON17/
aws s3 ls --no-sign-request s3://camelyon-dataset/CAMELYON17/annotations/
aws s3 ls --no-sign-request s3://camelyon-dataset/CAMELYON17/masks/

mkdir -p raw_data/camelyon17/{images,annotations,masks}

# annotated_wsi_list.csv already exists
while IFS=, read -r fname tissue metastasis center; do
  [[ "$fname" == filename* ]] && continue

  aws s3 cp --no-sign-request \
    s3://camelyon-dataset/CAMELYON17/images/${fname} \
    raw_data/camelyon17/images/

  aws s3 cp --no-sign-request \
    s3://camelyon-dataset/CAMELYON17/annotations/${fname%.tif}.xml \
    raw_data/camelyon17/annotations/

  aws s3 cp --no-sign-request \
    s3://camelyon-dataset/CAMELYON17/masks/${fname%.tif}_mask.tif \
    raw_data/camelyon17/masks/
done < raw_data/camelyon17/annotated_wsi_list.csv
```

2. **Directory Structure** (after download):

```bash
raw_data/camelyon17
|-- annotated_wsi_list.csv
|-- annotations
|   |-- patient_000_node_4.xml
|   |-- ...
`-- images
    |-- patient_000_node_4.tif
    |-- ...
```

3. **Organize Files**

```bash
python move_camelyon17_annotated_tifs.py
```

(Modify that script to read `annotated_wsi_list.csv`, move/copy only those WSIs and XMLs into `datasets/camelyon17`, and optionally split into tumor/normal folders.)

4. **Final Directory Structure**

```bash
datasets/camelyon17
|-- annotations
|   |-- patient_000_node_4.xml
|   |-- ...
|-- masks              # if you generate masks from XML
|   |-- patient_000_node_4_mask.tif
|   |-- ...
|-- 0_normal
|   |-- patient_000_node_4.tif
|   |-- ...
|-- 1_tumor
|   |-- patient_004_node_4.tif
|   |-- ...
|-- annotated_wsi_list.csv
|-- n_shot_dataset_maker_camelyon17.py
|-- train_validation_test_splitter_camelyon17.py
`-- train_validation_test_reverse_camelyon17.py
```

# TCGA
To download the TCGA Lung Cancer dataset, run the following script. This will download the slides listed in
the [LUAD manifest](./manifests/0_luad/gdc_manifest_20230520_101102.txt)
and [LUSC manifest](./manifests/1_lusc/gdc_manifest_20230520_101010.txt) to the `datasets/tcga/{luad, lusc}`
directory. Each slide will be stored in its own directory, named according to its ID in the manifest.

```bash
chmod +x download_dataset.sh
./download_tcga_lung.sh
```

# SICAP-MIL

To our last check, the website providing SICAP-MIL slides was down, so we followed the approach of using the final patches provided by the creators' repository.
The dataset can be downloaded from [this link](https://1drv.ms/u/c/012ee12cadd5b31d/QR2z1a0s4S4ggAFkkwAAAAAA1zWdVQwViPV9Fw) as provided by the SICAP-MIL paper authors.

After downloading the file, run this command to organize SICAP:

Assuming the downloaded file is in the following format:
```
base_folder_path/
                annotation_masks/
                dataframes/
                patches/
                slides/
```

Run:
```
python sicap_splitter.py --base-path <base_folder_path>
```

This will generate SICAP and slide_labels.csv in the datasets/sicap-mil directory.