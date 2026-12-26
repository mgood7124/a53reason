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
pkg install clang make ncurses git
make
./a53reason --help
```

For Cortex-A53 tuning: `make clean && make ARCH_CFLAGS=-mcpu=cortex-a53`.

## Trainer

Run `./a53train --data corpus.txt --hidden 32 --seq 16`. The trainer includes atomic float checkpoints, resume, int8 A53R export, optional adaptive sequence length, profiling, and resource telemetry. See [docs/TRAINING.md](docs/TRAINING.md).

## Model format

See [docs/FORMAT.md](docs/FORMAT.md). Matrices are row-major signed int8 with one float scale per matrix.

## License

MIT. See [LICENSE](LICENSE).
