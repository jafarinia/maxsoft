python train.py \
  --dataset camelyon17 --arch "inverted-softmax-pooling" \
  --num_epochs 500 \
    --softmax_beta 5 \
  --embedding '<base_path>/NavMIL/embeddings/camelyon17/clam/no_otsu/patches/stratified_60_20_20_rand42/fold_0/UNI_init_0|1024' \
  --l2normed_embeddings 0 --lr 0.02 --weight_decay 0.0005 \
  --weight_init__weight_init_i__weight_init_b "['xavier_uniform', 'xavier_uniform', 'xavier_uniform']" \
