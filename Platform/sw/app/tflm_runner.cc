#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

// Build with APP_DEFINES=-DTFLM_OP_PROFILE to get per-op mcycle totals.
#ifdef NPU_JOB_PROF
extern "C" void npu_prof_reset(void);
extern "C" void npu_prof_print(void);
#endif
#ifdef NPU_DDR_DIAG
extern "C" void npu_diag_inference_done(void);
extern "C" void npu_ddr_diag(void);
#endif
#include "op_profiler.h"  // NpuOpBoundary (and OpProfiler)
#ifdef TFLM_OP_PROFILE
#include <new>
#endif

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

void tflm_run_inference(void) {
  reset_profile_state();

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);

#ifdef TFLM_OP_PROFILE
  // Placement new: a static object would need __dso_handle/atexit (bare metal).
  alignas(OpProfiler) static uint8_t op_profiler_mem[sizeof(OpProfiler)];
  OpProfiler& op_profiler = *new (op_profiler_mem) OpProfiler();
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr,
                                       &op_profiler);
#else
  // Tells the NPU driver where operators start (X reuse, npu_driver.h).
  NpuOpBoundary op_boundary;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr,
                                       &op_boundary);
#endif
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);
    npu_reuse_barrier();  // the CPU just wrote the inputs

    printf("Running inference...\n");
#ifdef TFLM_OP_PROFILE
    op_profiler.Reset();
#endif
#ifdef NPU_JOB_PROF
    npu_prof_reset();
#endif
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
#ifdef TFLM_OP_PROFILE
    printf("Per-op cycles (test case %u):\n", (unsigned)sample_index);
    op_profiler.Print("cycles");
#endif
#ifdef NPU_JOB_PROF
    npu_prof_print();
#endif
#ifdef NPU_DDR_DIAG
    npu_diag_inference_done();
#endif
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
#ifdef NPU_DDR_DIAG
  npu_ddr_diag();
#endif
}