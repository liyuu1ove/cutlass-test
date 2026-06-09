CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
SM ?= 80

TARGET := fmha_reference_bench
SRC := fmha_reference_bench.cu

INCLUDES := \
	-I../../include \
	-I../../tools/util/include \
	-I.

NVCCFLAGS := \
	-std=c++17 \
	-O3 \
	--use_fast_math \
	--expt-relaxed-constexpr \
	-lineinfo \
	-arch=sm_$(SM) \
	$(INCLUDES)

RUN_ARGS ?= --b=16 --h=16 --q=1024 --k=1024 --d=128 --iterations=50 --warmup=5

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC)

run: $(TARGET)
	./$(TARGET) $(RUN_ARGS)

clean:
	rm -f $(TARGET)
