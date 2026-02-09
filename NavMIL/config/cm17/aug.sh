# select --aug as either "per_slide" or "per_patch"
python train.py \
    --additional_embeddings "aug1_embedding_path aug2_embedding_path aug3_embedding_path" \
    --arch "inverted-softmax-pooling" \
    --aug "per_patch/per_slide" \
    --dataset "camelyon17" \
    --embedding "clam/no_otsu/patches/stratified_60_20_20_rand42/fold_0/DINO_dino_scratch_0|384" \
    --l2normed_embeddings 1 \
    --lr 0.1 \
    --num_classes 1 \
    --num_epochs 500 \
    --optimizer "adamw" \
    --scheduler "cosine" \
    --softmax_beta 5 \
    --weight_decay 0.05 \
    --weight_init__weight_init_i__weight_init_b "trunc_normal trunc_normal trunc_normal"