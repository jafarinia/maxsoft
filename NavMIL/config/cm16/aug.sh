# select --aug as either "per_slide" or "per_patch"
python train.py \
  --dataset camelyon16 --arch "inverted-softmax-pooling" \
  --num_epochs 500 \
  --softmax_beta 5 \
  --embedding '<base_path>/NavMIL/embeddings/camelyon16/single/sampled/fold1/fold1_50/DINO_scratch_1|384' \
  --l2normed_embeddings 1 --lr 0.1 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['trunc_normal', 'trunc_normal', 'trunc_normal']" \
  --aug "per_patch/per_slide" \
  --additional_embeddings "aug1_embedding_path aug2_embedding_path aug3_embedding_path" \
