python train.py \
  --dataset tcga --arch "inverted-softmax-pooling" \
  --num_epochs 500 \
    --softmax_beta 10 \
  --embedding '<base_path>/NavMIL/embeddings/tcga/DinoV1_orig_natural_2|384' \
  --l2normed_embeddings 1 --lr 0.02 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['xavier_uniform', 'xavier_uniform', 'xavier_uniform']" \
