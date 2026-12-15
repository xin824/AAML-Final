# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### Custom model architecture
We use a **custom (rewritten) model**: `Platform/sw/models/bert_medium_int8_opt.tflite`,
selected in `Platform/sw/project.mk` (committed with `git add -f`).
The model data header (`model_data.h` / `model_data.c`) is generated from this `.tflite`
by the existing `sw/Makefile` at build time.

The rewritten model is produced offline from the original `bert_medium_int8.tflite` by
`Platform/sw/host_sim/rewrite_model.cc` (`cd Platform/sw/host_sim && make model`).
The rewrites depend only on the model's quantization parameters and graph structure,
never on input values, and are mathematically equivalent for any input:

1. **Constant attention layers (layers 1, 3, 4, 6, 7, 8).** By exhaustively evaluating the
   int8 MUL/ADD chain before SOFTMAX with the TFLM reference arithmetic, the softmax input
   can only take one int8 value for every possible model input (the attention mask term is
   also quantized to 0). The softmax output is therefore a constant matrix, so the
   Q/K FULLY_CONNECTED, their RESHAPE/TRANSPOSE, Q·Kᵀ BATCH_MATMUL, scale MUL, mask ADDs
   and SOFTMAX are removed; P·V uses a constant P for one row, and the out-projection
   is computed for that row and broadcast by the residual ADD.
2. **CLS-only tail.** The model output only reads row 0 (`STRIDED_SLICE` before the
   pooler), so after the last attention residual ADD only row 0 is computed
   (LayerNorm, FFN, LayerNorm).

Verification: outputs are bit-identical to the original model on the 5 public tests and
30 random inputs (`host_sim`, see `Platform/sw/host_sim/README.md`).

### NPU and software build
- `make prog` builds the bitstream with the NPU; `make run` builds the firmware with default
  settings (FC/BATCH_MATMUL on the NPU, no extra flags needed).
- **`Platform/sw/runtime/linker.ld` was fixed**: the original `.bss` rule did not include the
  small-data sections (`.sbss*`, `.scommon`), so those zero-initialized variables were placed
  after `__bss_end` and never cleared by `crt0`. Because DDR keeps its contents across FPGA
  reprogramming, stale values there could break C++ static guards and counters
  (e.g. `total_pass_count`). `.sdata*`/`.sbss*` are now inside `.data`/`.bss`.
- Optional per-op cycle profile: `make -C Platform/sw all BUILD_DIR=$PWD/Platform/build/sw APP_DEFINES=-DTFLM_OP_PROFILE`.

### Custom operator
`AAML_LAYERNORM` (custom op, `tflm_patches/.../aaml_layernorm.cc`) replaces each LayerNorm
subgraph (MEAN, SQUARED_DIFFERENCE, RSQRT, MUL, SUB, ADD) of the rewritten model and
reproduces the same int8 arithmetic bit-exactly.
