ROOT := $(abspath ../../../..)
OUT := $(ROOT)/Platform/build/cpu-tests
RTL := $(ROOT)/Platform/hw/srcs/sources_1
VERILATOR ?= verilator
JOBS ?= 4
SEEDS ?= 1 300

# BootROM.v reads ../../../../boot/boot.hex: run from a directory four levels
# below a boot/ folder whose image jumps to the program at 0x60000000.
RUN := $(OUT)/run/a/b/c

.PHONY: test
test: $(OUT)/obj/VCPU
	mkdir -p $(RUN) $(OUT)/boot
	printf '600000B7\n00008067\n' > $(OUT)/boot/boot.hex
	cd $(RUN) && $(OUT)/obj/VCPU $(SEEDS)

$(OUT)/obj/VCPU: $(wildcard $(RTL)/imports/*.v $(RTL)/imports/*.sv) cpu_rand_test.cc Makefile
	mkdir -p $(OUT)
	$(VERILATOR) --cc --exe --build -j $(JOBS) -O3 -CFLAGS "-std=c++17 -O2" \
		-Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD -Wno-MULTIDRIVEN \
		-I$(RTL) -I$(RTL)/imports --Mdir $(OUT)/obj --top-module CPU \
		$(filter-out %/SoC.v,$(wildcard $(RTL)/imports/*.v $(RTL)/imports/*.sv)) \
		$(CURDIR)/cpu_rand_test.cc
