python train.py \
  --dataset sicap-mil --arch "inverted-softmax-pooling" \
  --num_epochs 500 --num_classes 3 \
    --softmax_beta 3.5 \
  --embedding '<base_path>/NavMIL/embeddings/sicap-mil/DinoV1_orig_natural_1|384' \
  --l2normed_embeddings 1 --lr 0.02 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['orthogonal', 'orthogonal', 'orthogonal']" \



