ROOT := $(abspath ../../../..)
OUT := $(ROOT)/Platform/build/npu-tests
TFLM := $(ROOT)/tflite-micro
MODEL := $(ROOT)/Platform/sw/models/bert_medium_int8.tflite
INCLUDES := -I$(TFLM) -I$(TFLM)/third_party/gemmlowp -I$(TFLM)/third_party/flatbuffers/include
REF := $(CURDIR)/fixtures.cc $(TFLM)/tensorflow/lite/kernels/internal/quantization_util.cc
CXXFLAGS := -std=c++17 -O2 -fwrapv

.PHONY: reference
reference: $(OUT)/reference_test
	$< $(MODEL)

$(OUT)/reference_test: reference_test.cc fixtures.h $(REF)
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) $(INCLUDES) reference_test.cc $(REF) -o $@

RTL := $(ROOT)/Platform/hw/srcs
VERILATOR ?= verilator
JOBS ?= 4
VERILOG_MODE := --language 1364-2005
SIM_FLAGS := $(VERILOG_MODE) --cc --exe --build -j $(JOBS) -CFLAGS "$(CXXFLAGS) $(INCLUDES)"

.PHONY: a
a: $(OUT)/gemm/Vnpu_gemm
	$< $(MODEL)

$(OUT)/gemm/Vnpu_gemm: $(RTL)/npu_gemm.v gemm_test.cc fixtures.h $(REF) Makefile
	mkdir -p $(OUT)/gemm
	$(VERILATOR) $(SIM_FLAGS) --Mdir $(OUT)/gemm --top-module npu_gemm \
		$(RTL)/npu_gemm.v $(CURDIR)/gemm_test.cc $(REF)

NPU_RTL := $(RTL)/NPU.v $(RTL)/npu_dispatch.v $(RTL)/npu_gemm.v
.PHONY: abi lint test
abi: $(OUT)/abi/VNPU
	$< $(MODEL)

$(OUT)/abi/VNPU: $(NPU_RTL) abi_test.cc fixtures.h $(REF) Makefile
	mkdir -p $(OUT)/abi
	$(VERILATOR) $(SIM_FLAGS) --Mdir $(OUT)/abi --top-module NPU \
		$(NPU_RTL) $(CURDIR)/abi_test.cc $(REF)

lint:
	$(VERILATOR) $(VERILOG_MODE) --lint-only --top-module NPU $(NPU_RTL)

test: reference a abi lint
