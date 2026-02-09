python train.py \
  --dataset sicap-mil --arch "inverted-softmax-pooling" \
  --num_epochs 500 --num_classes 3 \
    --softmax_beta 3.5 \
  --embedding '<base_path>/NavMIL/embeddings/sicap-mil/provgiga_init_0|1536' \
  --l2normed_embeddings 0 --lr 0.1 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['orthogonal', 'orthogonal', 'orthogonal']" \
