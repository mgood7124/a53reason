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


## Experimental CPU sequence models

The experimental CPU models are built from `src/experimental_v3.c`:

- `a53loop`: shared-weight iterative causal attention for next-byte prediction.
- `a53diff`: shared-weight masked-byte denoising with visible-context attention.

Run either model directly with `sh scripts/looped.sh` or `sh scripts/diffusion.sh`. For an automated train-and-compare session, use:

```sh
sh scripts/experimental.sh
```

The script builds both models, resumes/trains them in sequence, and generates samples. Modes are `train`, `looped`, `diffusion`, `infer`, `status`, and `corpus`. Set `UPDATES`, `DURATION`, `DATA`, `VALIDATION`, `PROMPT`, `TEMPERATURE`, and `TOP_K` to control the run. Example:

```sh
UPDATES=5000 DURATION=15m PROMPT="A short explanation:" TEMPERATURE=0.8 TOP_K=24 sh scripts/experimental.sh
```


### Larger public-domain corpus and independent validation

The starter corpus is intentionally tiny. To prepare a much larger corpus, download three public-domain books for training and reserve a fourth, unseen book for validation:

```sh
sh scripts/experimental.sh corpus
DATA=data/public-domain/train.txt VALIDATION=data/public-domain/validation.txt UPDATES=20000 sh scripts/experimental.sh train
PROMPT="The detective examined the evidence" DATA=data/public-domain/train.txt VALIDATION=data/public-domain/validation.txt sh scripts/experimental.sh infer
```

The corpus builder uses Project Gutenberg plain-text editions of *Alice's Adventures in Wonderland*, *Pride and Prejudice*, and *Frankenstein* for training, with *The Adventures of Sherlock Holmes* held out for validation. It strips Gutenberg boilerplate and supports `--refresh` to redownload. The model accepts `--validation FILE`; when omitted, it retains its original final-10%-of-file validation split. Independent validation is more informative than a random byte split, although a single held-out book is not a comprehensive language benchmark. Keep the same corpus split when resuming so best-checkpoint comparisons remain meaningful.

## Experimental CPU architecture v3

The experimental launchers now build the v3 backend: a byte-level shared-iteration network with trainable Q/K/V and output projections, learned position embeddings, residual connections, layer normalization, and a tanh feed-forward sublayer. The looped predictor attends over the preceding context; the denoiser attends bidirectionally over visible bytes while learning to reconstruct randomly masked bytes. It uses C11 and CPU AdamW with global gradient clipping and a decaying learning rate. Context is 128 bytes, hidden width 16, feed-forward width 32, and three shared-weight refinement passes. The implementation uses reverse-mode scalar autodiff; memory use is higher than the original small prototype and training speed should be measured on-device.

The looped model uses A53X3 checkpoints (`looped-v3.a53x`); the position-aware masked-query denoiser uses A53D5 checkpoints (`diffusion-v5.a53x`). Best-validation snapshots are stored as `.best` files. Existing A53X3 looped checkpoints remain compatible; earlier diffusion checkpoints are automatically preserved with an `.incompatible.bak` suffix and must be retrained. Inference automatically prefers the best-validation snapshot when available. They do not overwrite the earlier A53X2 checkpoints. `make a53loop a53diff` builds the v3 backend. Temperature, top-k, and recent-byte repetition controls are exposed through `TEMPERATURE` and `TOP_K`. The offline integration suite `sh scripts/test-experimental.sh` builds both executables, checks shell/CLI interfaces, trains both on temporary synthetic corpora, verifies best checkpoints and inference, and tests resume. GitHub Actions runs this suite on relevant pushes. V3 is a small byte-level research model, not a production Transformer or evidence of sentence-level capability; evaluate held-out loss and manually inspect generated text.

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


## Local agent and tool calling

A constrained experimental agent loop is available on top of the A53R byte model. Build and train its tool-use behavior with:

```sh
sh scripts/agent-train.sh
sh scripts/agent.sh "What is 19 * 23?"
```

The runtime supports calculator, local clock, and read-only workspace-root file tools. It uses a TOOL/observation/FINAL protocol and intentionally does not expose arbitrary shell, network, or file-write access. See [docs/AGENT.md](docs/AGENT.md) for protocol, training guidance, limitations, and evaluation targets. The small starter demonstrations are not sufficient to create a reliable general-purpose agent; use a larger mixed corpus and evaluate held-out tool tasks.
