# A53Reason

A small, dependency-free ARM64 inference-runtime experiment for constrained Android/Termux devices.

**Target:** Qualcomm MSM8952 / Cortex-A53-class ARM64, NEON, roughly 1 GiB free RAM.
**Runtime:** C11, POSIX `mmap`, no llama.cpp, no BLAS, no external runtime libraries.

## Important scope

This is an engine prototype, **not a trained reasoning model**. The deterministic demo model is only for smoke tests and does not produce meaningful language or reasoning. A useful model must be trained or converted into the documented A53R format.

The 20 tokens/second figure is a target, not a guarantee; actual performance must be measured on the device. The runtime uses a single thread to limit memory pressure.

## Build in Termux

```sh
pkg update
pkg install clang make ncurses git termux-elf-cleaner
make
./a53reason --help
```

When available, the build automatically runs `termux-elf-cleaner --api-level 24` on both binaries to strip unsupported ELF metadata that can trigger Android linker warnings. You can also clean existing binaries manually with `termux-elf-cleaner --api-level 24 ./a53reason ./a53train`. This addresses ELF metadata warnings, not missing shared-library symbols or ABI incompatibilities.

For Cortex-A53 tuning: `make clean && make ARCH_CFLAGS=-mcpu=cortex-a53`.

## Trainer

Run `./a53train --data corpus-replacement.txt --hidden 64 --seq 32 --optimizer adamw --duration 30m`. The default trainer optimizer is AdamW; fresh runs default to hidden 64 and BPTT 32. Use `--duration 30m` (or `1800`, `1h`) for a wall-clock limit; duration includes pauses and can be combined with `--updates`. The corpus must contain at least `seq + 1` bytes; the trainer now rejects shorter input rather than spinning without updates. The trainer includes CPU-only AdamW (default), Lion, and AdEMAMix optimizers; optimizer moments and step are saved in version-2 checkpoints for exact resume. Select with `--optimizer adamw|lion|ademamix`, or use `OPTIMIZER=lion sh scripts/a53.sh train`. Use the same optimizer when resuming a version-2 checkpoint (for example, `OPTIMIZER=lion sh scripts/a53.sh resume`). All three optimizers use decoupled 0.01 weight decay on matrices/embeddings/output weights (not biases), and global gradient clipping at 5.0. Legacy version-1 checkpoints remain loadable with fresh optimizer state. The trainer includes atomic float checkpoints, resume, int8 A53R export, optional adaptive sequence length, profiling, resource telemetry, and a validation-based overfit monitor with conservative automatic learning-rate reduction. Press `i` during training for inference diagnostics: fixed repeatable prompts, greedy-versus-sampled output, top next-byte probabilities, corpus byte-frequency context, and current validation loss. See [docs/TRAINING.md](docs/TRAINING.md). Training milestones and checkpoint cadence are configured in the repository-root [`.goal`](.goal) file. It defines update-based safety-checkpoint milestones, per-objective `validation` thresholds, the long-term `target_validation`, and `checkpoint_every` (default 500 updates). Update counts never mark an objective complete: each objective requires its validation-loss threshold to be met on three consecutive validation evaluations. The UI shows the active objective and confirmation count. Objective completion is logged and writes a separate named checkpoint; update milestones continue to create safety checkpoints independently. The default objectives now progressively target validation losses from 2.00 down to 1.30 nats/byte and describe expected sentence-level behaviours. These are experimental targets, not guarantees; sentence quality must be manually evaluated on fixed unseen prompts. The append-only `a53reason-goals.log` records the complete configured goal list at startup and again at each milestone, plus a timestamped snapshot of update/token counts, losses, validation target and gap, learning rate, gradient norm, elapsed time, corpus, and checkpoint paths. The trainer UI shows the log path and warns if writing fails. Override the file with `--goals path`, or override only the save interval with `--save-every N` (`0` disables periodic saves; exit still attempts a final save).

## Inference

Run `./run-inference.sh "your prompt"`. Generated tokens are bytes, not Unicode characters; default output escapes non-printable bytes as `\\xNN`. Use `HEX=1 ./run-inference.sh "prompt"` to inspect byte values, or `RAW=1` for unfiltered bytes. Set `TOKENS=200 TEMPERATURE=0.8` to tune generation. The CLI also supports `--temperature F`, `--hex`, and `--raw`. Temperature sampling is enabled by default; use `--temperature 0.0001` for effectively greedy selection.

## Termux helper scripts

The scripts directory provides a small workflow layer. They are POSIX shell scripts and can be run explicitly with `sh` (no executable-bit setup required):

```sh
git pull --ff-only
sh scripts/a53.sh setup       # install packages and build
sh scripts/a53.sh status      # inspect binaries, corpus, model and checkpoint
sh scripts/doctor.sh          # prerequisite and artifact checks
sh scripts/corpus-report.sh  # inspect corpus size and sample
sh scripts/a53.sh train       # start a new training session
sh scripts/a53.sh resume      # resume from the checkpoint
sh scripts/a53.sh infer "hello there"
sh scripts/a53.sh bench
```

The unified helper accepts environment overrides such as `UPDATES=5000`, `HIDDEN=64`, `SEQ=32`, `DURATION=30m`, `TOKENS=200`, and `TEMPERATURE=0.8`. For example:

```sh
UPDATES=5000 SEQ=8 sh scripts/a53.sh train
TOKENS=200 TEMPERATURE=0.8 sh scripts/a53.sh infer "hello there"
BENCH_STEPS=50000 sh scripts/a53.sh bench
```

`build` runs ordinary `make` and preserves your model/checkpoint. The explicit `clean-build` command runs `make clean`, which removes both binaries and generated model/checkpoint files; use it only when you intend to discard those artifacts.

A diagnostic pass checks files and prerequisites, not whether the model has learned useful language. The included `corpus-replacement.txt` is an approximately 20 KiB original starter corpus with varied technical explanations, dialogue, short narrative, and general prose. It is intended for exercising the training pipeline and diagnostics, not for producing coherent general text or a production model. Loss falling is evidence of fitting the corpus, not proof of generalization. The benchmark reports recurrent matrix-vector steps per second, not generated tokens per second.


## Experimental CPU sequence-model prototypes

Two separate experimental CPU executables are available and do not share or overwrite RNN checkpoints:

- `a53loop`: a byte-level, three-iteration shared-weight attention encoder. Its byte embeddings and output head are trainable; gradients are propagated through the three attention iterations.
- `a53diff`: a masked-byte denoising model. Training randomly masks context positions and learns to reconstruct a selected masked byte; inference progressively fills masked positions from left to right.

Both use CPU AdamW, deterministic held-out validation on the final 10% of the corpus, and checkpoints containing model weights plus AdamW moments and step count. Checkpoints use the `A53X2` format. Earlier `A53X1` experimental checkpoints are incompatible; when starting a new training run, the launcher preserves an old checkpoint as `.v1.bak` before creating the new format. RNN checkpoints are unaffected.

Build both with `make`. No-argument launchers start a default 20,000-update run using `corpus-replacement.txt`:

```sh
sh scripts/looped.sh
sh scripts/diffusion.sh
```

A unified no-argument workflow is also available. It builds both executables, resumes/trains the looped and diffusion checkpoints in sequence, and prints inference samples from both for a side-by-side check:

```sh
sh scripts/experimental.sh
```

Use `sh scripts/experimental.sh --help` for modes and overrides. For example, `UPDATES=100000 DURATION=30m PROMPT="A short explanation:" sh scripts/experimental.sh` trains each model for up to 30 minutes (or 100,000 updates), then samples both. Modes include `train`, `looped`, `diffusion`, `infer`, and `status`. This orchestrates the existing prototypes; it does not turn them into full Transformer or state-of-the-art text-diffusion architectures.

Both support `train`, `resume`, `infer`, and `bench`; for example, `DURATION=30m sh scripts/looped.sh`, `UPDATES=50000 sh scripts/diffusion.sh resume`, or `PROMPT="A short explanation:" sh scripts/looped.sh infer`. Checkpoints are `looped.a53x` and `diffusion.a53x`; set `DATA`, `CHECKPOINT`, `UPDATES`, or `DURATION` to override defaults. Training reserves the final 10% of the corpus for validation, so provide at least 500 bytes. These are compact byte-level experiments, not production-scale language models or full-size Transformer/diffusion architectures. Validation loss measures performance on the held-out corpus tail; it does not guarantee general sentence quality.

## Experimental CPU architecture v3

The experimental launchers now build the v3 backend: a byte-level shared-iteration network with trainable Q/K/V and output projections, learned position embeddings, residual connections, layer normalization, and a tanh feed-forward sublayer. The looped predictor attends over the preceding context; the denoiser attends bidirectionally over visible bytes while learning to reconstruct randomly masked bytes. It uses C11 and CPU AdamW with global gradient clipping and a decaying learning rate. Context is 128 bytes, hidden width 16, feed-forward width 32, and three shared-weight refinement passes. The implementation uses reverse-mode scalar autodiff; memory use is higher than the original small prototype and training speed should be measured on-device.

V3 checkpoints are `looped-v3.a53x` and `diffusion-v3.a53x`; they do not overwrite A53X2 checkpoints. Existing v2 executables are rebuilt from the v3 source by `make a53loop a53diff`. The unified `sh scripts/experimental.sh` workflow trains both and runs samples. V3 remains a small byte-level research model, not a production Transformer or evidence of sentence-level capability. Evaluate held-out loss and manually inspect generated text.

## Model format

See [docs/FORMAT.md](docs/FORMAT.md). Matrices are row-major signed int8 with one float scale per matrix.

## License

MIT. See [LICENSE](LICENSE).


### Remove generated logs and checkpoints

From the repository directory, preview the files that would be removed:

```sh
sh scripts/clean-artifacts.sh --dry-run
```

Run interactively to confirm deletion, or pass `--yes` to skip the prompt:

```sh
sh scripts/clean-artifacts.sh
sh scripts/clean-artifacts.sh --yes
```

The script scans only the repository root and removes generated `*.log`, `*.ckpt`, and `*.a53r` files. It does not remove source files, corpora, the `.goal` configuration, or training binaries. Stop training before cleanup; deleting a checkpoint while the trainer is running can interfere with saving or recovery.
