# A53R v1 binary model format

All fields are little-endian; intended first target is Android ARM64 (little-endian).

Header (`sizeof(A53RHeader)`, currently 40 bytes on supported ABIs):
- 8-byte magic: `A53RNN1` followed by NUL
- u32 version (=1), hidden size H, vocabulary (=256), reserved
- four f32 scales: embedding, input matrix, recurrent matrix, output matrix

Payload, with no padding:
1. `E[256][H]`: signed int8 embeddings
2. `Wx[H][H]`: signed int8 input projection
3. `Wh[H][H]`: signed int8 recurrent projection
4. `Wo[256][H]`: signed int8 output projection
5. `bh[H]`: float32 hidden bias
6. `bo[256]`: float32 output bias

Rows are contiguous. A matrix value is dequantized as `q * matrix_scale`.
The reference implementation accumulates in float32 and applies tanh to the
hidden state. It uses greedy argmax; production sampling is not implemented.

The trainer exports trained matrices by independently quantising each matrix
to signed int8 and retaining float32 biases. The loader rejects unsupported
versions, dimensions above 512, and any file whose exact length does not match
the validated layout. Models are memory-mapped read-only.
