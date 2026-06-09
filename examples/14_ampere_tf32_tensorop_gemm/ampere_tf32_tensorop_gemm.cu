/***************************************************************************************************
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/**
Please check example 07 and 08 for the basics of tensor op gemm kernels.  On NVIDIA Ampere/Ada
architecture, most concept still holds.  The two main differences are

1. NVIDIA Ampere architecture introduces a new series of tensor core instructions (see 
   include/cutlass/arch/mma_sm80.h) which are more efficient on Ampere.

2. NVIDIA Ampere architecture uses cp_async() to build multistage software pipeline to better hide
   latency (see include/cutlass/gemm/threadblock/mma_multistage.h)

Moreover, NVIDIA Ampere architecture starts supporting tfloat32 (see include/cutlass/tfloat32.h)
data types in tensor cores.  One big advantage is that we can load in fp32 data and convert them
implicitly to tf32 inside the GEMM kernel which means no change is needed to accelerate traditional
fp32 data by using NVIDIA Ampere architecture.
*/

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#include "cutlass/util/command_line.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/device/gemm.h"
#include "cutlass/util/reference/host/tensor_compare.h"
#include "cutlass/util/reference/host/tensor_copy.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/tensor_view_io.h"

#include "helper.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Result structure
struct Result {

  double runtime_ms;
  double gflops;
  cutlass::Status status;
  cudaError_t error;
  bool passed;

  //
  // Methods
  //

  Result(
    double runtime_ms = 0,
    double gflops = 0,
    cutlass::Status status = cutlass::Status::kSuccess,
    cudaError_t error = cudaSuccess
  ):
    runtime_ms(runtime_ms), gflops(gflops), status(status), error(error), passed(true) { }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

// Command line options parsing
struct Options {

  bool help;

  cutlass::gemm::GemmCoord problem_size;
  int batch_count;
  float alpha;
  float beta;

  bool reference_check;
  int iterations;
  std::vector<int> l2_cache_sizes_kb;
  std::string l2_window;
  float l2_hit_ratio;
  
  Options():
    help(false),
    problem_size({4096, 4096, 4096}),
    batch_count(1),
    reference_check(true),
    iterations(20),
    l2_window("b"),
    l2_hit_ratio(1.0f),
    alpha(1),
    beta() { }

  bool valid() {
    return true;
  }

  // Parses the command line
  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);

    if (cmd.check_cmd_line_flag("help")) {
      help = true;
    }

    cmd.get_cmd_line_argument("m", problem_size.m());
    cmd.get_cmd_line_argument("n", problem_size.n());
    cmd.get_cmd_line_argument("k", problem_size.k());

    cmd.get_cmd_line_argument("alpha", alpha);
    cmd.get_cmd_line_argument("beta", beta);
    
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_arguments("l2-cache-sizes-kb", l2_cache_sizes_kb);
    cmd.get_cmd_line_argument("l2-window", l2_window);
    cmd.get_cmd_line_argument("l2-hit-ratio", l2_hit_ratio);
    cmd.get_cmd_line_argument("reference-check", reference_check, reference_check);

  }

  /// Prints the usage statement.
  std::ostream & print_usage(std::ostream &out) const {

    out << "14_ampere_tf32_tensorop_gemm example\n\n"
      << "  This example uses the CUTLASS Library to execute FP16 tensorop GEMM computations.\n\n"
      << "Options:\n\n"
      << "  --help                      If specified, displays this usage statement.\n\n"
      << "  --m=<int>                   GEMM M dimension\n"
      << "  --n=<int>                   GEMM N dimension\n"
      << "  --k=<int>                   GEMM K dimension\n"
      << "  --alpha=<f32>               Epilogue scalar alpha\n"
      << "  --beta=<f32>                Epilogue scalar beta\n\n"
      << "  --iterations=<int>          Number of profiling iterations to perform.\n"
      << "  --l2-cache-sizes-kb=<ints>  Comma-separated persisting L2 set-aside sizes to sweep.\n"
      << "                              Default: 0%,25%,50%,75%,100% of device max.\n"
      << "  --l2-window=<a|b|none>      Device allocation marked with the access policy window.\n"
      << "                              Default: b.\n"
      << "  --l2-hit-ratio=<f32>        Fraction of the window marked persisting. Default: 1.0.\n"
      << "  --reference-check=<bool>    Enables the reference GEMM correctness check.\n\n";

    out << "\n\nExamples:\n\n"
      << "$ ./examples/14_ampere_tf32_tensorop_gemm/14_ampere_tf32_tensorop_gemm --m=1024 --n=512 --k=1024 \\\n"
      << "     --alpha=2 --beta=0.707 \n\n";

    return out;
  }

  /// Compute performance in GFLOP/s
  double gflops(double runtime_s) const {

    // Number of real-valued multiply-adds 
    int64_t fmas = problem_size.product() * batch_count;
    
    // Two flops per multiply-add
    return 2.0 * double(fmas) / double(1.0e9) / runtime_s;
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

std::vector<int> default_l2_cache_sizes_kb(cudaDeviceProp const &props) {
  int max_kb = props.persistingL2CacheMaxSize / 1024;
  std::vector<int> sizes;

  for (int fraction = 0; fraction <= 4; ++fraction) {
    int size_kb = (max_kb * fraction) / 4;
    if (sizes.empty() || sizes.back() != size_kb) {
      sizes.push_back(size_kb);
    }
  }

  return sizes;
}

cudaError_t set_l2_cache_policy(
    cudaStream_t stream,
    cudaDeviceProp const &props,
    void *base_ptr,
    size_t num_bytes,
    int requested_l2_cache_size_kb,
    float hit_ratio,
    size_t &actual_l2_cache_size_bytes,
    size_t &actual_window_bytes) {

  size_t requested_bytes = size_t(std::max(requested_l2_cache_size_kb, 0)) * 1024;
  actual_l2_cache_size_bytes =
      std::min(requested_bytes, size_t(props.persistingL2CacheMaxSize));

  cudaError_t error =
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, actual_l2_cache_size_bytes);
  if (error != cudaSuccess) {
    return error;
  }

  actual_window_bytes = 0;

  cudaStreamAttrValue stream_attribute;
  stream_attribute.accessPolicyWindow.base_ptr = nullptr;
  stream_attribute.accessPolicyWindow.num_bytes = 0;
  stream_attribute.accessPolicyWindow.hitRatio = 0.0f;
  stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
  stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

  if (base_ptr && actual_l2_cache_size_bytes > 0) {
    actual_window_bytes = std::min(num_bytes, size_t(props.accessPolicyMaxWindowSize));
    stream_attribute.accessPolicyWindow.base_ptr = base_ptr;
    stream_attribute.accessPolicyWindow.num_bytes = actual_window_bytes;
    stream_attribute.accessPolicyWindow.hitRatio = std::max(0.0f, std::min(hit_ratio, 1.0f));
    stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  }

  return cudaStreamSetAttribute(
      stream,
      cudaStreamAttributeAccessPolicyWindow,
      &stream_attribute);
}

///////////////////////////////////////////////////////////////////////////////////////////////////

// The code section below describes datatype for input, output matrices and computation between
// elements in input matrices.
using ElementAccumulator = cutlass::half_t;                   // <- data type of accumulator
using ElementComputeEpilogue = ElementAccumulator;  // <- data type of epilogue operations
using ElementInputA = cutlass::half_t;                  // <- data type of elements in input matrix A
using ElementInputB = cutlass::half_t;                       // <- data type of elements in input matrix B
using ElementOutput = cutlass::half_t;                       // <- data type of elements in output matrix D

// The code section below describes matrix layout of input and output matrices. Column Major for
// Matrix A, Row Major for Matrix B and Row Major for Matrix C
using LayoutInputA = cutlass::layout::RowMajor;
using LayoutInputB = cutlass::layout::ColumnMajor;
using LayoutOutput = cutlass::layout::RowMajor;

// This code section describes whether you want to use tensor cores or regular SIMT cores on GPU SM
using MMAOp = cutlass::arch::OpClassTensorOp;

// This code section describes CUDA SM architecture number.
// RTX 6000 Ada supports these SM80 mma.sync FP16 tensor core instructions.
using SmArch = cutlass::arch::Sm80;

// This code section describes the tile size a thread block will compute
using ShapeMMAThreadBlock =
    cutlass::gemm::GemmShape<128, 128, 64>;  // <- threadblock tile M = 128, N = 128, K = 16
// This code section describes tile size a warp will compute
using ShapeMMAWarp = cutlass::gemm::GemmShape<64, 64, 64>;  // <- warp tile M = 64, N = 64, K = 16
// This code section describes the size of MMA op
using ShapeMMAOp = cutlass::gemm::GemmShape<16, 8, 16>;  // <- MMA Op tile M = 16, N = 8, K = 16

// This code section describes how threadblocks are scheduled on GPU
using SwizzleThreadBlock = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

// This code section describes the epilogue part of the kernel
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,                                     // <- data type of output matrix
    128 / cutlass::sizeof_bits<ElementOutput>::value,  // <- the number of elements per vectorized
                                                       // memory access. For a byte, it's 16
                                                       // elements. This becomes the vector width of
                                                       // math instructions in the epilogue too
    ElementAccumulator,                                // <- data type of accumulator
    ElementComputeEpilogue>;  // <- data type for alpha/beta in linear combination function

// Number of pipelines you want to use.
// RTX 6000 Ada has a smaller opt-in shared memory limit than A100, so keep this
// at 3 stages for the 128x128x64 FP16 mainloop.
constexpr int NumStages = 3;

using Gemm = cutlass::gemm::device::Gemm<ElementInputA,
                                         LayoutInputA,
                                         ElementInputB,
                                         LayoutInputB,
                                         ElementOutput,
                                         LayoutOutput,
                                         ElementAccumulator,
                                         MMAOp,
                                         SmArch,
                                         ShapeMMAThreadBlock,
                                         ShapeMMAWarp,
                                         ShapeMMAOp,
                                         EpilogueOp,
                                         SwizzleThreadBlock,
                                         NumStages>;

int run(Options &options, cudaDeviceProp const &props) {

  // Create a tuple of problem size for matrix multiplication
  cutlass::gemm::GemmCoord problem_size = options.problem_size;

  // Initialize tensors using CUTLASS helper functions
  cutlass::HostTensor<ElementInputA, LayoutInputA> tensor_a(
      problem_size.mk());  // <- Create matrix A with dimensions M x K
  cutlass::HostTensor<ElementInputB, LayoutInputB> tensor_b(
      problem_size.kn());  // <- Create matrix B with dimensions K x N
  cutlass::HostTensor<ElementOutput, LayoutOutput> tensor_c(
      problem_size.mn());  // <- Create matrix C with dimensions M x N
  cutlass::HostTensor<ElementOutput, LayoutOutput> tensor_d(
      problem_size.mn());  // <- Create matrix D with dimensions M x N used to store output from
                           // CUTLASS kernel
  cutlass::HostTensor<ElementOutput, LayoutOutput> tensor_ref_d(
      problem_size.mn());  // <- Create matrix D with dimensions M x N used to store output from
                           // reference kernel

  // Fill input and output matrices on host using CUTLASS helper functions
  cutlass::reference::host::TensorFillRandomUniform(
      tensor_a.host_view(),
      1,
      ElementInputA(4),
      ElementInputA(-4),
      0);  // <- Fill matrix A on host with uniform-distribution random data
  cutlass::reference::host::TensorFillRandomUniform(
      tensor_b.host_view(),
      1,
      ElementInputB(4),
      ElementInputB(-4),
      0);  // <- Fill matrix B on host with uniform-distribution random data
  cutlass::reference::host::TensorFillRandomUniform(
      tensor_c.host_view(),
      1,
      ElementOutput(4),
      ElementOutput(-4),
      0);  // <- Fill matrix C on host with uniform-distribution random data
  cutlass::reference::host::TensorFill(
      tensor_d.host_view());  // <- fill matrix D on host with zeros
  cutlass::reference::host::TensorFill(
      tensor_ref_d.host_view());  // <- fill matrix D for reference on host with zeros

  // Copy data from host to GPU
  tensor_a.sync_device();
  tensor_b.sync_device();
  tensor_c.sync_device();
  tensor_d.sync_device();
  tensor_ref_d.sync_device();

  size_t a_bytes = size_t(problem_size.m()) * size_t(problem_size.k()) * sizeof(ElementInputA);
  size_t b_bytes = size_t(problem_size.k()) * size_t(problem_size.n()) * sizeof(ElementInputB);

  std::vector<int> l2_cache_sizes_kb = options.l2_cache_sizes_kb;
  if (l2_cache_sizes_kb.empty()) {
    l2_cache_sizes_kb = default_l2_cache_sizes_kb(props);
  }

  // Initialize alpha and beta for dot product computation
  ElementComputeEpilogue alpha = ElementComputeEpilogue(options.alpha);
  ElementComputeEpilogue beta = ElementComputeEpilogue(options.beta);

  // Split K dimension into 1 partitions
  int split_k_slices = 1;

  // Create a tuple of gemm kernel arguments. This is later passed as arguments to launch
  // instantiated CUTLASS kernel
  typename Gemm::Arguments arguments{problem_size,  // <- problem size of matrix multiplication
                                     tensor_a.device_ref(),  // <- reference to matrix A on device
                                     tensor_b.device_ref(),  // <- reference to matrix B on device
                                     tensor_c.device_ref(),  // <- reference to matrix C on device
                                     tensor_d.device_ref(),  // <- reference to matrix D on device
                                     {alpha, beta},          // <- tuple of alpha and beta
                                     split_k_slices};        // <- k-dimension split factor

  // Using the arguments, query for extra workspace required for matrix multiplication computation
  size_t workspace_size = Gemm::get_workspace_size(arguments);

  // Allocate workspace memory
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

  // Instantiate CUTLASS kernel depending on templates
  Gemm gemm_op;

  // Check the problem size is supported or not 
  cutlass::Status status = gemm_op.can_implement(arguments);
  CUTLASS_CHECK(status);

  // Initialize CUTLASS kernel with arguments and workspace pointer
  status = gemm_op.initialize(arguments, workspace.get());
  CUTLASS_CHECK(status);

  cudaStream_t stream;
  cudaError_t cuda_error = cudaStreamCreate(&stream);
  if (cuda_error != cudaSuccess) {
    std::cerr << "cudaStreamCreate() failed: " << cudaGetErrorString(cuda_error) << std::endl;
    return -1;
  }

  //
  // Construct events
  //

  cudaEvent_t events[2];

  for (auto & event : events) {
    cuda_error = cudaEventCreate(&event);
    if (cuda_error != cudaSuccess) {
      std::cerr << "cudaEventCreate() failed: " << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }
  }

  void *l2_window_ptr = nullptr;
  size_t l2_window_bytes = 0;
  if (options.l2_window == "a") {
    l2_window_ptr = tensor_a.device_data();
    l2_window_bytes = a_bytes;
  } else if (options.l2_window == "b") {
    l2_window_ptr = tensor_b.device_data();
    l2_window_bytes = b_bytes;
  } else if (options.l2_window != "none") {
    std::cerr << "Invalid --l2-window value. Expected a, b, or none." << std::endl;
    return -1;
  }

  std::cout << "Device L2 cache size: " << props.l2CacheSize / 1024 << " KiB" << std::endl;
  std::cout << "Max persisting L2 set-aside: "
            << props.persistingL2CacheMaxSize / 1024 << " KiB" << std::endl;
  std::cout << "Access policy max window: "
            << props.accessPolicyMaxWindowSize / 1024 << " KiB" << std::endl;
  std::cout << "L2 window: " << options.l2_window
            << ", bytes: " << l2_window_bytes
            << ", hit ratio: " << options.l2_hit_ratio << std::endl;
  std::cout << "l2_cache_size_kb,actual_l2_cache_size_kb,actual_window_kb,runtime_ms,gflops"
            << std::endl;

  Result last_result;

  for (int l2_cache_size_kb : l2_cache_sizes_kb) {
    size_t actual_l2_cache_size_bytes = 0;
    size_t actual_window_bytes = 0;
    cuda_error = set_l2_cache_policy(
        stream,
        props,
        l2_window_ptr,
        l2_window_bytes,
        l2_cache_size_kb,
        options.l2_hit_ratio,
        actual_l2_cache_size_bytes,
        actual_window_bytes);

    if (cuda_error != cudaSuccess) {
      std::cerr << "Failed to set persisting L2 cache policy: "
                << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    status = gemm_op(stream);
    CUTLASS_CHECK(status);
    cuda_error = cudaStreamSynchronize(stream);
    if (cuda_error != cudaSuccess) {
      std::cerr << "Warmup cudaStreamSynchronize() failed: "
                << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    // Record an event at the start of a series of GEMMs
    cuda_error = cudaEventRecord(events[0], stream);
    if (cuda_error != cudaSuccess) {
      std::cerr << "cudaEventRecord() failed: " << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    //
    // Run profiling loop
    //

    for (int iter = 0; iter < options.iterations; ++iter) {
      // Launch initialized CUTLASS kernel
      status = gemm_op(stream);
      CUTLASS_CHECK(status);
    }

    //
    // Stop profiling loop
    //

    // Record an event when the GEMMs are complete
    cuda_error = cudaEventRecord(events[1], stream);
    if (cuda_error != cudaSuccess) {
      std::cerr << "cudaEventRecord() failed: " << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    // Wait for work on the device to complete.
    cuda_error = cudaEventSynchronize(events[1]);
    if (cuda_error != cudaSuccess) {
      std::cerr << "cudaEventSynchronize() failed: " << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    // Measure elapsed runtime
    float runtime_ms = 0;
    cuda_error = cudaEventElapsedTime(&runtime_ms, events[0], events[1]);
    if (cuda_error != cudaSuccess) {
      std::cerr << "cudaEventElapsed() failed: " << cudaGetErrorString(cuda_error) << std::endl;
      return -1;
    }

    // Compute average runtime and GFLOPs.
    last_result.runtime_ms = double(runtime_ms) / double(options.iterations);
    last_result.gflops = options.gflops(last_result.runtime_ms / 1000.0);

    std::cout << l2_cache_size_kb << ","
              << actual_l2_cache_size_bytes / 1024 << ","
              << actual_window_bytes / 1024 << ","
              << last_result.runtime_ms << ","
              << last_result.gflops << std::endl;
  }

  size_t restored_l2_cache_size_bytes = 0;
  size_t restored_window_bytes = 0;
  (void)set_l2_cache_policy(
      stream,
      props,
      nullptr,
      0,
      0,
      0.0f,
      restored_l2_cache_size_bytes,
      restored_window_bytes);

  // Cleanup
  for (auto event : events) {
    (void)cudaEventDestroy(event);
  }
  (void)cudaStreamDestroy(stream);

  bool passed = true;

  if (options.reference_check) {
    // Create instantiation for device reference gemm kernel
    cutlass::reference::device::Gemm<ElementInputA,
                                     LayoutInputA,
                                     ElementInputB,
                                     LayoutInputB,
                                     ElementOutput,
                                     LayoutOutput,
                                     ElementComputeEpilogue,
                                     ElementComputeEpilogue>
        gemm_device;

    // Launch device reference gemm kernel
    gemm_device(problem_size,
                alpha,
                tensor_a.device_ref(),
                tensor_b.device_ref(),
                beta,
                tensor_c.device_ref(),
                tensor_ref_d.device_ref());

    // Wait for kernels to finish
    cudaDeviceSynchronize();

    // Copy output data from CUTLASS and reference kernel to host for comparison
    tensor_d.sync_host();
    tensor_ref_d.sync_host();

    // Check if output from CUTLASS kernel and reference kernel are equal or not
    passed = cutlass::reference::host::TensorEquals(
      tensor_d.host_view(),
      tensor_ref_d.host_view());
  }

  std::cout << (passed ? "Passed" : "Failed") << std::endl;

  return (passed ? 0  : -1);
}

int main(int argc, const char **argv) {
  
  bool notSupported = false;

  // Tensor Core operations exposed with mma.sync and ldmatrix are first available in CUDA 11.0.
  //
  // CUTLASS must be compiled with CUDA 11.0 Toolkit or later to run this example.
  if (!(__CUDACC_VER_MAJOR__ >= 11)) {
    std::cerr << "Tensor Core operations must be compiled with CUDA 11.0 Toolkit or later." << std::endl;
    notSupported = true;
  }

  cudaDeviceProp props;

  cudaError_t error = cudaGetDeviceProperties(&props, 0);
  if (error != cudaSuccess) {
    std::cerr << "cudaGetDeviceProperties() returned an error: " << cudaGetErrorString(error) << std::endl;
    return -1;
  }

  if (!((props.major * 10 + props.minor) >= 80)) {
    std::cerr << "This example must be run on a machine with compute capability at least 80."
              << std::endl;
    notSupported = true;
  }

  if (notSupported) {
    // Returning zero so this test passes on older Toolkits. Its actions are no-op.
    return 0;
  }

  Options options;
  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }

  printf("%d x %d x %d FP16 tensor op Matrix Multiply\n", \
    options.problem_size.m(), options.problem_size.n(), options.problem_size.k());

  if (!options.valid()) {
    std::cerr << "Invalid problem." << std::endl;
    return -1;
  }

  return run(options, props);
}
