To train DINO (DINO domain) on each dataset, please use the following commands. You can adjust the `num_workers` parameter according to your setup.

### For CAMELYON16, CAMELYON17, and TCGA:
You can simply pass the training split directory (created in the previous step) path for `<path to the training patches>`.

```bash
torchrun main_dino.py \
    --arch vit_small \
    --batch_size_per_gpu=128 \
    --data_path <path to patches from train split> \
    --output_dir <output directory to save the logs and checkpoints>
```

### For SICAP-MIL:
Use the following command:
```bash
# SICAP
torchrun main_dino.py \
  --arch vit_small \
  --patch_size 16 \
  --out_dim 65536 \
  --norm_last_layer false \
  --warmup_teacher_temp 0.04 \
  --teacher_temp 0.07 \
  --warmup_teacher_temp_epochs 30 \
  --use_fp16 false \
  --weight_decay 0.04 \
  --weight_decay_end 0.4 \
  --clip_grad 0 \
  --batch_size_per_gpu 64 \
  --epochs 400 \
  --freeze_last_layer 1 \
  --lr 0.0005 \
  --warmup_epochs 10 \
  --min_lr 1e-05 \
  --global_crops_scale 0.25 1.0 \
  --local_crops_scale 0.05 0.25 \
  --local_crops_number 10 \
  --seed 0 \
  --num_workers 10 \
  --world_size 16 \
  --ngpus 8 \
  --nodes 2 \
  --optimizer adamw \
  --momentum_teacher 0.996 \
  --use_bn_in_head false \
  --drop_path_rate 0.1 \
  --data_path <path to the training patches> \
  --output_dir <output directory to save the logs and checkpoints>
```