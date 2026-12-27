# Agent runtime

A53Reason's primary runtime is a CPU-only looped Transformer with a supervised structured tool-action head. The RNN runtime has been retired.

## Protocol

The model generates a plan and may emit a single-line action:

    TOOL {"name":"calculator","expression":"19*23"}

The runtime evaluates the auxiliary action classifier over the Transformer hidden representation. If the selected class is confident (0.55 or higher), it canonicalizes the generated argument into that tool's schema. Otherwise, the generated name is retained but still checked against the fixed allowlist. The result is appended as an observation and the model gets another bounded generation pass. A final response uses FINAL:.

## Tools

- calculator(expression): in-process arithmetic parser; no eval, shell or external process.
- clock(): local system time.
- read_file(path): read-only file in workspace root. Absolute paths, nested paths, traversal and symlinks are rejected.
- remember(value): append a line to local memory.
- memory_search(query): retrieve matching memory lines.

There is no arbitrary shell, network, process execution or general file-write tool. File contents and tool observations are untrusted inputs.

## Persistent state

The memory file defaults to agent-memory.txt. The trajectory log defaults to agent-trajectories.txt. Each execution is recorded with reward 1 on success and 0 on failure. Keep these files local and review them before training: they can contain private prompts and file excerpts.

## Training

Run:

    sh scripts/agent-train.sh

The workflow combines the general corpus, authored demonstrations, generated arithmetic trajectories and reward-labeled replay examples. A held-out synthetic validation set is generated separately. The five-class action head is trained with a reward-baselined policy-gradient loss at exact TOOL boundaries; tool-call positions are oversampled. Tool-call positions are oversampled during training because they are sparse in ordinary byte streams.

## Reward feedback

The trainer includes successful and failed tool trajectories. A fixed 0.5 reward baseline reinforces successful action classes and discourages failed ones; successful trajectories are replayed twice more. This is offline REINFORCE-style policy-gradient learning for the action head, not PPO or online RL over the complete language policy. Execution success is a narrow reward signal; final-answer quality still requires separate evaluation.

## Evaluation

- sh scripts/test-agent.sh: deterministic parser, calculator, path and memory tests.
- sh scripts/eval-agent.sh: held-out tool-use prompts against a trained checkpoint.
- agent-trajectories.txt: inspect exact actions, observations and reward outcomes.

Track action selection accuracy, valid schema rate, argument accuracy, execution success and grounded final-answer accuracy. Do not use language-model loss as a substitute for these metrics.

## Model limitations

The current configuration is tiny: byte vocabulary 256, width 16, context 128, feed-forward width 32 and three shared Transformer passes. It is designed as an ARM64/Termux research prototype. Use more diverse demonstrations and a substantially larger training corpus before expecting broad agent capabilities.
