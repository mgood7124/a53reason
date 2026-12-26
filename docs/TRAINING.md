# Training and checkpoints

Install the Termux dependencies:

```sh
pkg update
pkg install clang make ncurses git
```

Train a byte-level tanh RNN:

```sh
./a53train --data corpus.txt --hidden 32 --seq 16 \
  --checkpoint a53reason.ckpt --save-every 500 --output model.a53r
```

The trainer writes an atomic float32 recovery checkpoint periodically and on exit. The quantized A53R inference model is exported on exit; press `e` to export at any time. Press `s` to save a checkpoint immediately. Resume with the same hidden size:

```sh
./a53train --data corpus.txt --hidden 32 --seq 16 \
  --resume a53reason.ckpt --checkpoint a53reason.ckpt --output model.a53r
```

The checkpoint stores weights, update/token counters, learning rate, and EMA loss. SGD has no momentum state to restore. It does not store the corpus cursor, so a resumed run starts again at the beginning of the corpus. The A53R export quantizes each matrix independently to signed int8 and keeps biases as float32.

## Adaptive sequence length and telemetry

`--auto-seq` selects an initial BPTT length from `/proc/meminfo` and can resize the training workspaces between 8, 16, and 32 steps based on recent measured throughput and available memory. `--memory-budget MiB` sets a minimum free-RAM reserve (default 256 MiB) that adaptive sizing must preserve; the trainer refuses values below 64 MiB. It is a conservative heuristic, not a guarantee of optimality. `--profile` prints accumulated forward/backward compute time on exit. The dashboard reports process RSS, system available memory, CPU pressure (when the kernel exposes `/proc/pressure/cpu`), and throughput. Missing `/proc` interfaces are displayed as unavailable.

The dashboard includes an overfit monitor. It marks a watch when validation rises between checks or the validation/train EMA gap widens, and raises an overfit-risk warning after at least two consecutive validation increases with a gap above 0.20 nats. These are heuristics, not a proof: compare several evaluations and inspect fixed inference prompts. The on-screen tips suggest lowering the learning rate, stopping at a good checkpoint, and adding clean, varied text when the warning persists. A falling training loss by itself is not evidence of overfitting.

The display is capped at 60 refreshes per second; training is not throttled to 60 updates per second. The throughput figure is training bytes/tokens processed per second, not generated inference tokens/sec.

Controls: `q` quit, space pause/resume, Up/Down arrows adjust the learning rate (15% per press), `i` pause and run a prompt against the current in-memory weights, `s` save checkpoint, `e` export inference model. Live inference accepts a prompt of up to 255 bytes and generates up to 256 bytes at temperature 0.8; it does not update weights or export/quantize them. Press any key after the completion to resume the previous training pause state.

This is a small byte-prediction training experiment, not a finished reasoning model. Use a substantial, clean corpus and evaluate generated output before treating the result as useful.

## Stateful recurrent training

Training now carries the hidden state from one contiguous BPTT chunk into the next, while detaching gradients at each chunk boundary. This is truncated BPTT with persistent forward context: the model can condition on more than the current 8/16/32-byte gradient window without retaining an unbounded computation graph. The state is reset only when the training stream wraps to the start of the corpus. Validation likewise keeps its hidden state across sampled contiguous windows rather than resetting it at every window.

Fresh models use row-orthogonal recurrent weights with a 0.9 gain. This gives the recurrent pathway a controlled initial scale and reduces immediate signal decay compared with small independent random recurrent weights. Existing checkpoints retain their learned recurrent weights; the new initialization applies only when starting a new model. Checkpoints do not serialize the transient hidden-state carry, so resuming starts with a zero state and warms it from the corpus.

## Choosing BPTT empirically

Run the repeatable comparison from the repository root:

```sh
pkg install util-linux
chmod +x scripts/bench-bptt.sh
UPDATES=1000 scripts/bench-bptt.sh corpus.txt
```

The script compares hidden=32 with BPTT 8, 16, and 32, using separate checkpoint/export files under `bench-bptt/`. Compare training tokens/sec, final EMA loss, and forward/backward timings. Keep the setting that improves throughput without materially worsening loss or exhausting the configured RAM reserve. For a conservative adaptive run, use:

```sh
./a53train --data corpus.txt --hidden 32 --auto-seq --memory-budget 256 \
  --checkpoint a53reason.ckpt --save-every 500 --output model.a53r --profile
```

## Validation and overfitting checks

For sufficiently large corpora, the trainer automatically reserves the final 10% of the input file as a held-out validation segment; only the first 90% is used for gradient updates. The dashboard shows validation cross-entropy and perplexity separately from training loss. Validation is evaluated at startup and every 500 updates. It uses the current weights without modifying them. Very short corpora (less than roughly twice the BPTT window) are trained in full and show validation as unavailable.

Watch the trend rather than a single value: if training loss keeps falling while validation loss rises for several evaluations, the model is beginning to overfit. Compare the same fixed inference prompts at checkpoints as a qualitative complement; stochastic completions can vary between runs.
