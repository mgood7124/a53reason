./a53train \
  --data corpus.txt \
  --hidden 32 \
  --auto-seq \
  --resume a53reason.ckpt \
  --checkpoint a53reason.ckpt \
  --output model.a53r
