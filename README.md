# A53Reason

A53Reason is a small, CPU-only looped-Transformer research runtime with a local agent and structured tool calling. It targets constrained ARM64/Termux devices and builds with C11 and Clang.

**The RNN backend has been retired.** The primary runtime is now built from src/agent_transformer.c. No RNN inference, recurrent checkpoint, ncurses trainer, BLAS, CUDA, PyTorch, or llama.cpp dependency is part of the primary build.

## Architecture

The primary model is a compact byte-level looped Transformer:
- 256-byte vocabulary and learned byte/position embeddings
- causal attention with query, key, value and output projections
- residual connections, normalization and a feed-forward sublayer
- three shared-weight refinement passes
- AdamW training with global gradient clipping
- auxiliary five-class action head for calculator, clock, read_file, remember and memory_search

The current research configuration is width 16, context 128 and feed-forward width 32. It is deliberately small and should not be confused with a production-scale language model.

## Build

Termux:

    pkg install clang make git
    make a53reason

Build every CPU target:

    make

Targets:
- a53reason: primary looped-Transformer agent and trainer
- a53loop: looped next-byte Transformer experiment
- a53diff: masked-byte denoising experiment

The legacy RNN runtime, A53RNN model loader and TUI trainer are no longer built or required.

## Train the agent

    sh scripts/agent-train.sh

This combines a general corpus, hand-authored tool demonstrations, generated synthetic tool trajectories and reward-labeled execution replay. It creates a separate synthetic validation set and trains the language and action heads together.

Common controls:

    UPDATES=50000 DURATION=1h CHECKPOINT=agent-v1.a53x sh scripts/agent-train.sh

The training command uses CPU AdamW. Checkpoints retain optimizer state and a best-validation snapshot.

## Run the agent

    sh scripts/agent.sh "What is 19 * 23? Use the calculator."

Or:

    ./a53reason agent --checkpoint agent-v1.a53x \
      --prompt "Read README.md and summarize it" \
      --workspace . --memory agent-memory.txt \
      --replay agent-trajectories.txt --max-turns 6

Supported tools:
- calculator: safe arithmetic parser for +, -, *, / and parentheses
- clock: local system time
- read_file: read-only files directly inside the workspace root
- remember: append a local memory entry
- memory_search: retrieve matching memory lines

Tool calls are schema-checked and bounded. The runtime does not expose arbitrary shell execution, network access, process execution or general file writes. Tool outputs are fed back as observations, allowing multiple action/observation cycles.

## Agent learning and evaluation

The action head is a trainable five-class classifier over the final Transformer representation. It is supervised at tool-call boundaries and can override a generated tool name when sufficiently confident. JSON arguments are still validated by the runtime.

Every tool execution is recorded in agent-trajectories.txt with reward 1 for successful execution and 0 for errors. The trainer includes both successful and failed trajectories, replays successes twice more, and uses their reward labels to update the action head. The action head receives an offline REINFORCE-style policy-gradient update from tool rewards with a fixed 0.5 baseline. This is not full online RL or PPO over the complete language policy.

Generate reproducible synthetic traces:

    sh scripts/generate-agent-data.sh

Run deterministic tool/runtime tests:

    sh scripts/test-agent.sh

Run held-out tool tasks against a trained checkpoint:

    sh scripts/eval-agent.sh

The benchmark reports successful tool executions, not just token loss. Evaluate tool selection, schema validity, argument accuracy, execution success and final-answer correctness separately.

## Other CPU experiments

The independent looped and diffusion experiments remain available:

    sh scripts/looped.sh
    sh scripts/diffusion.sh
    sh scripts/experimental.sh

They are research comparisons; the primary agent uses the new A53X4 Transformer/action-head checkpoint. The separate denoising experiment still uses A53D5. Earlier A53X3/A53D5 and A53RNN checkpoints are not compatible with the new action-head architecture. Preserve old checkpoints separately if you need them.

## Documentation

- docs/AGENT.md — agent protocol, tools, memory, training and evaluation
- docs/TRAINING.md — Transformer training workflow
- docs/FORMAT.md — checkpoint format and compatibility

## Scope and limitations

This is a small byte-level research model, not a competitive general-purpose assistant. The tiny architecture and limited corpus constrain language quality and tool reliability. Tool demonstrations and synthetic arithmetic traces teach protocol behavior but do not guarantee broad competence. Use a substantial clean corpus, held-out tasks and manual review. The action head receives offline REINFORCE-style policy-gradient updates from execution rewards; this is not full online RL over the language policy.

## License

MIT. See LICENSE.
