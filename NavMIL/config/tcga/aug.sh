# select --aug as either "per_slide" or "per_patch"
python train.py \
  --dataset tcga --arch "inverted-softmax-pooling" \
  --num_epochs 500 \
    --softmax_beta 10 \
  --embedding '<base_path>/NavMIL/embeddings/tcga/DINO_scratch_100e1_0|384' \
  --l2normed_embeddings 1 --lr 0.002 --weight_decay 0.005 \
  --weight_init__weight_init_i__weight_init_b "['trunc_normal', 'trunc_normal', 'trunc_normal']" \
  --aug "per_patch/per_slide" \
  --additional_embeddings "aug1_embedding_path aug2_embedding_path aug3_embedding_path"