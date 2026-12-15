# host_sim/Makefile
# Build the same TFLM sources (tflite-micro + tflm_patches) with the host g++
# so that model / kernel changes can be checked in seconds on a PC.
#
#   make            build ./build/host_sim
#   make run        run the 5 public tests on the original model
#   make clean
#
# Kernel changes: edit files in ../tflm_patches as usual, then `make` again
# (the patched tree is re-synced automatically).

SHELL := /bin/bash
CXX   ?= g++
CC    ?= gcc

SW_DIR    := $(abspath ..)
TFLM_ROOT := $(abspath ../../../tflite-micro)
PATCH_DIR := $(SW_DIR)/tflm_patches
BUILD     := $(abspath build)
SRC       := $(BUILD)/src
OBJ       := $(BUILD)/obj

# Keep float behaviour as close to the RV32 soft-float build as possible.
OPT ?= -O2
COMMON := $(OPT) -g -ffp-contract=off -fno-fast-math -MMD -MP $(HOST_DEFINES)
CXXFLAGS := $(COMMON) -std=c++11 -fno-rtti -fno-exceptions -fpermissive -w
CFLAGS   := $(COMMON) -std=c11 -w
INCLUDES := -I$(SW_DIR) -I$(SW_DIR)/app -I$(SW_DIR)/project -I$(SW_DIR)/models \
            -I$(SRC) -I$(SRC)/third_party/flatbuffers/include \
            -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy -I.

PATCH_FILES := $(shell find $(PATCH_DIR) -type f 2>/dev/null)
SRC_STAMP   := $(BUILD)/src.stamp
PATCH_STAMP := $(BUILD)/patch.stamp

# Same source filter as sw/Makefile (debug_log.cc is kept: host prints to stderr).
TFLM_SRCS = $(shell find $(SRC) \( -name "*.cc" -o -name "*.c" \) 2>/dev/null | \
              grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|/testing/|test_helper|mock_micro_graph|fake_micro_context|recording_")
TFLM_OBJS = $(patsubst $(SRC)/%,$(OBJ)/tflm/%.o,$(TFLM_SRCS))

# NPU driver + software NPU model (cfu_raw_op on the host always goes to software_cfu_raw).
# -no-pie + static buffers keep every address below 4 GiB (32-bit descriptor).
APP_SRCS := host_main.cc op_profiler.cc $(SW_DIR)/project/tflm_ops.cc \
            $(SW_DIR)/app/npu_driver.cc $(SW_DIR)/app/npu_sw_model.cc \
            $(SW_DIR)/app/software_cfu.cc $(HOST_EXTRA_SRCS)
APP_OBJS := $(patsubst %,$(OBJ)/app/%.o,$(notdir $(APP_SRCS)))

.PHONY: all run clean prepare tools model
all: prepare
	@$(MAKE) --no-print-directory $(BUILD)/host_sim

prepare: $(PATCH_STAMP)

$(SRC_STAMP):
	@mkdir -p $(SRC)
	@echo ">> [host] copying TFLM source"
	@cp -r $(TFLM_ROOT)/tensorflow $(TFLM_ROOT)/third_party $(SRC)/
	@touch $@

$(PATCH_STAMP): $(SRC_STAMP) $(PATCH_FILES)
	@echo ">> [host] applying tflm_patches + compatibility fixes"
	@if [ -d $(PATCH_DIR) ]; then cp -r $(PATCH_DIR)/. $(SRC)/; fi
	@find $(SRC) -type f \( -name "*.h" -o -name "*.cc" -o -name "*.c" \) -exec perl -pi -e 's/std::fmax/fmax/g; s/std::fmin/fmin/g; s/std::round/round/g; s/std::expm1/expm1/g; s/std::isnan/isnan/g; s/std::isinf/isinf/g' {} +
	@perl -pi -e 's/TF_LITE_GLOBAL_STD_PREFIX std/TF_LITE_GLOBAL_STD_PREFIX/g' $(SRC)/tensorflow/lite/kernels/internal/cppmath.h
	@perl -pi -e 's/^(\s*)AddEthosU/$$1\/\/ AddEthosU/; s/^(\s*)AddAudio_Spectrogram/$$1\/\/ AddAudio_Spectrogram/; s/^(\s*)AddMFCC/$$1\/\/ AddMFCC/' $(SRC)/tensorflow/lite/micro/all_ops_resolver.cc
	@touch $@

# TFLM goes into an archive so only the objects actually needed get linked.
$(BUILD)/libtflm.a: $(TFLM_OBJS)
	@rm -f $@
	@ar rcs $@ $^

$(BUILD)/host_sim: $(APP_OBJS) $(BUILD)/libtflm.a
	@echo ">> [host] link $@"
	@$(CXX) -no-pie -o $@ $(APP_OBJS) $(BUILD)/libtflm.a -lm

$(OBJ)/tflm/%.cc.o: $(SRC)/%.cc $(PATCH_STAMP)
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ)/tflm/%.c.o: $(SRC)/%.c $(PATCH_STAMP)
	@mkdir -p $(dir $@)
	@$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

vpath %.cc . $(SW_DIR)/project $(SW_DIR)/app $(dir $(HOST_EXTRA_SRCS))
$(OBJ)/app/%.cc.o: %.cc $(PATCH_STAMP)
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/rewrite_model: $(OBJ)/app/rewrite_model.cc.o $(BUILD)/libtflm.a
	@echo ">> [host] link $@"
	@$(CXX) -no-pie -o $@ $^ -lm

tools: prepare
	@$(MAKE) --no-print-directory $(BUILD)/rewrite_model

# Regenerate the deployed model from the original one and check it is
# bit-exact against the saved reference before it is used.
ORIG_MODEL := $(SW_DIR)/models/bert_medium_int8.tflite
OPT_MODEL  := $(SW_DIR)/models/bert_medium_int8_opt.tflite
model: all tools
	$(BUILD)/rewrite_model $(ORIG_MODEL) $(BUILD)/candidate.tflite
	$(BUILD)/host_sim -m $(BUILD)/candidate.tflite -q -r 30 --cmp ref/original_r30.bin
	cp $(BUILD)/candidate.tflite $(OPT_MODEL)
	@echo ">> [host] $(OPT_MODEL) updated (bit-exact)"

run: all
	$(BUILD)/host_sim

clean:
	rm -rf $(BUILD)

-include $(shell find $(OBJ) -name "*.d" 2>/dev/null)
