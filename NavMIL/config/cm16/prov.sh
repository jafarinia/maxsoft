python train.py \
  --dataset camelyon16 --arch "inverted-softmax-pooling" \
  --num_epochs 500 \
  --softmax_beta 5 \
  --embedding '<base_path>/NavMIL/embeddings/camelyon16/single/sampled/fold1/fold1_50/provgiga_init_2|1536' \
  --l2normed_embeddings 0 --lr 0.02 --weight_decay 0.05 \
  --weight_init__weight_init_i__weight_init_b "['xavier_uniform', 'xavier_uniform', 'xavier_uniform']" \
