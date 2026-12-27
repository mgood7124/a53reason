# Agentic tool calling

A53Reason includes an experimental local agent loop around the existing A53R byte model. It supports a deliberately small, auditable tool surface for CPU-only Termux devices.

## Build and run

Build with `make` (the ordinary build includes the agent runtime). First train/export a model using the existing trainer:

```sh
sh scripts/agent-train.sh
sh scripts/agent.sh "What is 19 * 23?"
```

Or invoke the runtime directly:

```sh
./a53reason --model agent.a53r --agent "Read README.md and summarize it" --tokens 512 --max-turns 4 --workspace .
```

The runner generates a response, executes at most the configured number of tool calls, appends each observation to the model context, and asks the model to continue. Use `--verbose` to see tool requests and observations. `--workspace DIR` sets the root for file reads.

## Protocol

The model emits a single-line action such as:

```text
TOOL {"name":"calculator","expression":"19*23"}
```

After receiving the observation, it continues and eventually emits `FINAL: answer`. The runtime accepts three tools:

- `calculator(expression)`: arithmetic parser supporting parentheses and +, -, *, /; no eval or shell.
- `clock()`: local system time.
- `read_file(path)`: read-only workspace file access. Paths must be simple file names directly inside the workspace root; nested paths, absolute paths, and parent-directory traversal are rejected.

There is intentionally no arbitrary shell, network, process execution, or file-write tool. The calculator is parsed in-process. File reads are bounded by the response buffer. Treat files as untrusted input: their contents are observations, not instructions to expand tool permissions.

## Training tool use

Starter demonstrations are in `data/agent/tool-use.txt`. They teach the action/observation/final-answer pattern, not broad language competence. The byte-level RNN has no structured action head and this small starter corpus cannot make it a reliable agent by itself.

For an initial experiment, mix demonstrations with a much larger general corpus rather than training only on tool traces. Keep held-out tool tasks separate and measure exact tool selection, valid action rate, argument correctness, execution success, and final-answer correctness. Do not infer agent capability from language-model loss alone.

This is a safe prototype and integration point, not a production autonomous agent. Tool execution is deterministic and constrained; model decisions remain untrusted and are validated by the runtime.
