python train.py \
  --dataset sicap-mil --arch "inverted-softmax-pooling" \
  --num_epochs 500 --num_classes 3 \
    --softmax_beta 3.5 \
  --embedding '<base_path>/NavMIL/embeddings/sicap-mil/UNI_init_0|1024' \
  --l2normed_embeddings 0 --lr 0.002 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['trunc_normal', 'trunc_normal', 'trunc_normal']" \
