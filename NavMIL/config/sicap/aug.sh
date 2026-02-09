# select --aug as either "per_slide" or "per_patch"
python train.py \
  --dataset sicap-mil --arch "inverted-softmax-pooling" \
  --num_epochs 500 --num_classes 3 \
    --softmax_beta 3.5 \
  --embedding '<base_path>/NavMIL/embeddings/sicap-mil/DINO_dino_sicap_800e_paper_0|384' \
  --l2normed_embeddings 1 --lr 0.002 --weight_decay 0.005 \
  --weight_init__weight_init_i__weight_init_b "['xavier_uniform', 'xavier_uniform', 'xavier_uniform']" \
  --aug "per_patch/per_slide" \
  --additional_embeddings "aug1_embedding_path aug2_embedding_path aug3_embedding_path"


  