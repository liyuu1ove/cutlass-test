SHELL := /bin/bash

CUTLASS_ROOT := $(abspath ../..)
BUILD_DIR ?= $(CUTLASS_ROOT)/build_ada
CUDA_HOME ?= /mnt/nfs/packages/x86_64/cuda/cuda-12.8
NVCC ?= $(firstword $(wildcard $(CUDA_HOME)/bin/nvcc) $(shell command -v nvcc 2>/dev/null) /usr/local/cuda/bin/nvcc)

TARGET := 14_ampere_tf32_tensorop_gemm
BIN := $(BUILD_DIR)/examples/14_ampere_tf32_tensorop_gemm/$(TARGET)

.PHONY: all configure build run clean print-bin

all: build

configure:
	cmake -S $(CUTLASS_ROOT) -B $(BUILD_DIR) \
	  -DCUTLASS_NVCC_ARCHS=89 \
	  -DCUTLASS_NVCC_ARCHS_ENABLED=89 \
	  -DCMAKE_CUDA_ARCHITECTURES=89 \
	  -DCMAKE_CUDA_COMPILER=$(NVCC) \
	  -DCUTLASS_ENABLE_TESTS=OFF \
	  -DCUTLASS_ENABLE_GTEST_UNIT_TESTS=OFF

build: configure
	cmake --build $(BUILD_DIR) --target $(TARGET) -j

run: build
	$(BIN) --l2-cache-sizes-kb=67584 --l2-window=b --l2-hit-ratio=1.0 --iterations=1 --reference-check=false

print-bin:
	@echo $(BIN)

clean:
	cmake --build $(BUILD_DIR) --target clean
