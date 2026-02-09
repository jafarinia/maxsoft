# Some commands only to test the code (scratch)

WANDB_MODE=disabled python train.py \
  --activation=relu \
  --arch=softmax-pooling \
  --softmax_beta 5 \
  --betas="[0.9, 0.999]" \
  --dataset=elephant \
  --lr=0.02 \
  --num_epochs=500 \
  --optimizer=adamw \
  --scheduler=cosine \
  --weight_decay=0.05 \
  --weight_init__weight_init_i__weight_init_b="['trunc_normal', 'xavier_uniform', 'trunc_normal']"

# l2 normed true or false?