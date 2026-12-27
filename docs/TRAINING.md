# A53Reason Transformer training

A53Reason's primary model is a CPU-only looped Transformer, not an RNN. It uses byte embeddings, learned positional embeddings, causal attention, residual connections, normalization, a feed-forward sublayer, and three shared-weight refinement passes. A small auxiliary action-classification head predicts five tool classes: calculator, clock, read_file, remember, and memory_search.

## Build

    make a53reason

The build has no BLAS, CUDA, PyTorch, llama.cpp, or external inference dependency. Clang and libm are sufficient. On Termux, install clang and make, then build.

## Train

    sh scripts/agent-train.sh

The trainer combines the general corpus, hand-written tool traces, deterministic synthetic arithmetic trajectories, and reward-labeled replay trajectories. It holds out a separately generated synthetic validation set. The action head receives an offline REINFORCE-style policy-gradient loss at tool-call boundaries, using a fixed 0.5 reward baseline; those positions are oversampled to address their rarity in byte streams.

Tune the run with UPDATES=50000 DURATION=1h CHECKPOINT=agent-v1.a53x sh scripts/agent-train.sh.

The looped Transformer trainer uses CPU AdamW with gradient clipping and a decaying learning rate. Checkpoints store model weights and optimizer moments. The .best checkpoint is selected by validation loss. The action head is part of the checkpoint and is versioned with the model format.

## Run

    sh scripts/agent.sh "What is 19 * 23? Use the calculator."

Direct invocation:

    ./a53reason agent --checkpoint agent-v1.a53x --prompt "Read README.md and summarize it" --workspace . --memory agent-memory.txt --replay agent-trajectories.txt --max-turns 6

Commands are train, resume, infer, agent, self-test, and bench. Use --tokens to bound generation and --max-turns to bound tool actions.

## Structured action head and decoding

The action head is a trainable five-class linear classifier over the final Transformer hidden state. Training labels are extracted from exact TOOL JSON demonstration boundaries. The agent evaluates the action head on the generated action context. When its confidence is at least 0.55, the runtime canonicalizes generated arguments into the selected tool's schema. Otherwise, it retains the generated tool name and still validates the request against the allowlist.

The runtime accepts these schemas:

- calculator: name and expression string
- clock: name only
- read_file: name and path string
- remember: name and value string
- memory_search: name and query string

Malformed requests and missing required arguments fail closed. Tool output is appended as an observation; the model then reasons again and either chooses another action or emits FINAL:.

## Planning, memory, and safety

The system prompt asks the model to plan, take one action at a time, inspect observations, revise its plan, and stop with a grounded final response. The persistent memory file is local text; remember appends and memory_search retrieves matching lines. Tool outcomes are written to a local trajectory log with reward 1 for successful execution and 0 for errors.

The only tools are arithmetic, local clock, read-only workspace-root file access, and local memory. File reads reject absolute paths, nested paths, parent traversal, and symlinks. There is no arbitrary shell, network, process execution, or general file-write tool. The model and file contents are untrusted; the runtime enforces the tool allowlist independently.

## Reward-weighted replay

Successful and failed trajectories are included with reward labels. The action head receives a one-step REINFORCE-style update using a fixed 0.5 baseline; successful trajectories are replayed twice more. This is offline policy-gradient learning for tool selection, not PPO or full online reinforcement learning of the language policy. The model never updates its own parameters during inference. Review the replay log before training because prompts and observations may contain private workspace content.

## Evaluation

Run deterministic runtime tests:

    sh scripts/test-agent.sh

Run held-out tool tasks against a trained checkpoint:

    sh scripts/eval-agent.sh

The benchmark reports successful tool executions divided by attempted tasks. Also inspect the replay log and measure tool-selection accuracy, valid action rate, argument correctness, execution success, and final-answer correctness. Language-model validation loss alone is not an agent benchmark.

## Limitations

The current Transformer is deliberately tiny (byte vocabulary, width 16, context 128, three shared passes). It is a research prototype for constrained CPU devices, not a competitive general-purpose language model. The action head is trained only on examples present in the corpus; add diverse, accurate tool traces and keep a held-out task set. Reward replay applies offline policy-gradient updates to the action head; it is not full online reinforcement learning of the complete language policy. The model must not be granted tools beyond the runtime's explicit allowlist.
