// Host (PC) runner for the BERT-Medium project.
// Runs the same TFLM reference kernels as the RISC-V build, so outputs should
// be bit-exact with the board.
//
// Usage: host_sim [options]
//   -m <file.tflite>  model to run (default ../models/bert_medium_int8.tflite)
//   -t <i>            run only public test i (0..4)
//   -r <N>            also run N random inputs (fixed seed, see -s)
//   -s <seed>         seed for random inputs (default 1)
//   -p                per-op profile (host nanoseconds, summed over all runs)
//   --dump <file>     save all outputs (raw float32) as a reference
//   --cmp  <file>     compare outputs bit-exactly against a saved reference
//   -q                quiet: only print summary lines
//   --npu-trace       print every NPU descriptor before START
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <vector>

#include "npu_driver.h"
#include "npu_sw_model.h"
#include "op_profiler.h"
#include "public_testbench.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

#ifndef HOST_ARENA_SIZE
#define HOST_ARENA_SIZE (64u * 1024u * 1024u)
#endif

static const int kSeq = 125;
static const int kVocab = 30522;
alignas(16) static uint8_t g_arena[HOST_ARENA_SIZE];
// Static (not heap) so that, with -no-pie, weight addresses fit in the 32-bit
// NPU descriptor just like on the board.
#ifndef HOST_MODEL_MAX
#define HOST_MODEL_MAX (64u * 1024u * 1024u)
#endif
alignas(16) static uint8_t g_model_buf[HOST_MODEL_MAX];

struct Sample {
  int32_t ids[kSeq];
  int32_t mask[kSeq];
  const float* golden;  // nullptr for random samples
  char name[32];
};

static uint32_t rng_state = 1;
static uint32_t rng() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return rng_state;
}

static void make_random(Sample* s, int k) {
  // Mix of lengths incl. the extremes 1 and 125.
  int len = (k % 4 == 0) ? kSeq : (k % 4 == 1) ? 1 + (int)(rng() % 3) : 1 + (int)(rng() % kSeq);
  for (int i = 0; i < kSeq; ++i) {
    if (i < len) {
      s->ids[i] = (i == 0) ? 101 : (i == len - 1 && len > 1) ? 102 : (int32_t)(rng() % kVocab);
      s->mask[i] = 1;
    } else {
      s->ids[i] = 0;
      s->mask[i] = 0;
    }
  }
  s->golden = nullptr;
  snprintf(s->name, sizeof(s->name), "random_%d(L=%d)", k, len);
}

static std::vector<uint8_t> read_file(const char* path) {
  std::vector<uint8_t> buf;
  FILE* f = fopen(path, "rb");
  if (!f) return buf;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  buf.resize(n);
  if (fread(buf.data(), 1, n, f) != (size_t)n) buf.clear();
  fclose(f);
  return buf;
}

int main(int argc, char** argv) {
  const char* model_path = "../models/bert_medium_int8.tflite";
  const char* dump_path = nullptr;
  const char* cmp_path = nullptr;
  int only_test = -1, n_random = 0;
  bool profile = false, quiet = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) only_test = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-r") && i + 1 < argc) n_random = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = (uint32_t)atoi(argv[++i]) | 1u;
    else if (!strcmp(argv[i], "-p")) profile = true;
    else if (!strcmp(argv[i], "-q")) quiet = true;
    else if (!strcmp(argv[i], "--npu-trace")) npu_set_trace(1);
    else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
    else if (!strcmp(argv[i], "--cmp") && i + 1 < argc) cmp_path = argv[++i];
    else { fprintf(stderr, "unknown option %s (see header of host_main.cc)\n", argv[i]); return 2; }
  }

  // Model buffer must stay alive and 16-byte aligned.
  std::vector<uint8_t> file = read_file(model_path);
  if (file.empty()) { fprintf(stderr, "cannot read model %s\n", model_path); return 1; }
  if (file.size() > sizeof(g_model_buf)) { fprintf(stderr, "model larger than HOST_MODEL_MAX\n"); return 1; }
  uint8_t* model_buf = g_model_buf;
  memcpy(model_buf, file.data(), file.size());

  const tflite::Model* model = tflite::GetModel(model_buf);
  if (model->version() != TFLITE_SCHEMA_VERSION) { fprintf(stderr, "schema mismatch\n"); return 1; }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  OpProfiler prof;
  NpuOpBoundary op_boundary;  // operator starts for the NPU driver (X reuse)
  tflite::MicroInterpreter interp(model, resolver, g_arena, sizeof(g_arena), nullptr,
                                  profile ? static_cast<tflite::MicroProfilerInterface*>(&prof)
                                          : &op_boundary);
  if (interp.AllocateTensors() != kTfLiteOk) { fprintf(stderr, "AllocateTensors failed\n"); return 1; }
  if (!quiet) printf("model=%s (%zu bytes), arena used=%zu bytes\n", model_path, file.size(),
                     interp.arena_used_bytes());

  // Find inputs by name, same rule as bert_stream_fe_profile.cc.
  TfLiteTensor* in_ids = nullptr;
  TfLiteTensor* in_mask = nullptr;
  // TFLM tensors carry no names, so read them from the flatbuffer.
  const tflite::SubGraph* sg = model->subgraphs()->Get(0);
  for (size_t i = 0; i < interp.inputs_size(); ++i) {
    const char* name = sg->tensors()->Get(sg->inputs()->Get(i))->name()->c_str();
    TfLiteTensor* t = interp.input(i);
    if (strstr(name, "input_ids")) in_ids = t;
    else if (strstr(name, "attention_mask")) in_mask = t;
  }
  if (!in_ids || !in_mask) { fprintf(stderr, "input tensors not found by name\n"); return 1; }
  TfLiteTensor* out = interp.output(0);

  std::vector<Sample> samples;
  for (int i = 0; i < PUBLIC_TEST_COUNT; ++i) {
    if (only_test >= 0 && i != only_test) continue;
    Sample s;
    memcpy(s.ids, public_input_ids[i], sizeof(s.ids));
    memcpy(s.mask, public_attention_mask[i], sizeof(s.mask));
    s.golden = public_golden_output[i];
    snprintf(s.name, sizeof(s.name), "public_test_%d", i);
    samples.push_back(s);
  }
  for (int k = 0; k < n_random; ++k) { Sample s; make_random(&s, k); samples.push_back(s); }

  std::vector<float> outputs;
  int pass = 0, fail = 0;
  if (profile) prof.Reset();
  npu_stats_reset();
  for (const Sample& s : samples) {
    memcpy(in_ids->data.i32, s.ids, sizeof(s.ids));
    memcpy(in_mask->data.i32, s.mask, sizeof(s.mask));
    npu_reuse_barrier();  // the CPU just wrote the inputs
    if (interp.Invoke() != kTfLiteOk) { printf("%s: Invoke failed\n", s.name); return 1; }
    const float* o = out->data.f;
    outputs.push_back(o[0]);
    outputs.push_back(o[1]);
    if (s.golden) {
      bool ok = fabsf(o[0] - s.golden[0]) <= 1e-4f && fabsf(o[1] - s.golden[1]) <= 1e-4f;
      ok ? ++pass : ++fail;
      if (!quiet || !ok)
        printf("%-22s out=[%.6f, %.6f] golden=[%.6f, %.6f] %s\n", s.name, o[0], o[1], s.golden[0],
               s.golden[1], ok ? "PASS" : "FAIL");
    } else if (!quiet) {
      printf("%-22s out=[%.6f, %.6f]\n", s.name, o[0], o[1]);
    }
  }
  if (pass + fail) printf("golden: %d PASS, %d FAIL\n", pass, fail);
  if (npu_enabled() && !samples.empty()) {
    const NpuStats* st = npu_stats();
    printf("npu: %lu jobs/inference, %.1f MMAC/inference (software NPU model)\n",
           (unsigned long)(st->jobs / samples.size()), st->macs / 1e6 / samples.size());
    uint32_t reused, stale;
    npu_sw_model_x_reuse(&reused, &stale);
    printf("npu: X reuse requested by %lu jobs/inference, taken by %lu, stale %lu\n",
           (unsigned long)(st->x_reuse / samples.size()),
           (unsigned long)(reused / samples.size()), (unsigned long)stale);
    if (stale) fail = 1;
  }

  int rc = fail ? 1 : 0;
  if (dump_path) {
    FILE* f = fopen(dump_path, "wb");
    fwrite(outputs.data(), sizeof(float), outputs.size(), f);
    fclose(f);
    printf("saved %zu outputs to %s\n", outputs.size(), dump_path);
  }
  if (cmp_path) {
    std::vector<uint8_t> ref = read_file(cmp_path);
    if (ref.size() != outputs.size() * sizeof(float)) {
      printf("cmp: reference has %zu values, this run has %zu (use the same -t/-r/-s)\n",
             ref.size() / sizeof(float), outputs.size());
      rc = 1;
    } else {
      int diff = 0;
      for (size_t i = 0; i < outputs.size(); ++i)
        if (memcmp(&outputs[i], ref.data() + i * sizeof(float), sizeof(float)) != 0) {
          if (diff < 10) printf("cmp: %s output[%zu] differs\n", samples[i / 2].name, i % 2);
          ++diff;
        }
      printf("cmp vs %s: %s (%d of %zu values differ)\n", cmp_path, diff ? "MISMATCH" : "BIT-EXACT",
             diff, outputs.size());
      if (diff) rc = 1;
    }
  }
  if (profile) {
    printf("\nper-op profile over %zu run(s) [host time, not board cycles]\n", samples.size());
    prof.Print("ns");
  }
  return rc;
}
