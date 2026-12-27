# A53Reason looped Transformer checkpoint format

The primary agent checkpoint uses the versioned A53X4 format. The independent masked-byte denoiser still uses its older A53D5 format and does not include the new action head. Both are native training checkpoints, not the legacy A53RNN inference format.

Each checkpoint contains:
- 8-byte magic (A53X4 or A53D6, NUL padded)
- six u32 metadata values: checkpoint version, diffusion flag, model width, vocabulary size, context length, shared loop count
- u64 completed update count and u64 optimizer step
- float32 parameter array
- float32 first-moment Adam state
- float32 second-moment Adam state

The model uses byte vocabulary 256, width 16, context 128, feed-forward width 32, and three shared-weight attention/refinement passes. Parameters include byte embeddings, position embeddings, query/key/value/output projections, feed-forward matrices and biases, language output projection and bias, plus a five-class structured tool-action head and its bias.

The checkpoint is written in the host's native little-endian representation; the supported deployment target is little-endian ARM64 and common little-endian development systems. Checkpoint metadata and exact array reads are validated when loading. A53X3/A53D5 and older checkpoints do not contain the action head and are intentionally incompatible; preserve or archive them separately before migration.

The runtime loads float32 checkpoints directly. Quantized deployment export is not yet implemented for this Transformer architecture.
