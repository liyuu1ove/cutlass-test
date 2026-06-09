#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/tensor_fill.h"

#include "collective/fmha_fusion.hpp"
#include "reference/fmha_reference.hpp"

using namespace cute;
using namespace cutlass::fmha::collective;

struct Options {
  bool help = false;
  bool error = false;

  int b = 16;
  int h = 16;
  int q = 1024;
  int k = 1024;
  int d = 128;
  int iterations = 50;
  int warmup = 5;
  uint64_t seed = 2026;
  bool verbose = false;
  bool causal = false;
  bool residual = false;

  void parse(int argc, char const** argv) {
    cutlass::CommandLine cmd(argc, argv);
    Options defaults;

    help = cmd.check_cmd_line_flag("help");
    if (help) {
      return;
    }

    cmd.get_cmd_line_argument("b", b, defaults.b);
    cmd.get_cmd_line_argument("h", h, -1);
    if (h == -1) {
      h = 2048 / d;
    }

    cmd.get_cmd_line_argument("q", q, -1);
    cmd.get_cmd_line_argument("k", k, -1);
    if (q == -1) q = k;
    if (k == -1) k = q;
    if (q == -1 && k == -1) q = k = defaults.q;

    if (b <= 0) {
      b = 16384 / k;
      if (b == 0) b = 1;
    }

    cmd.get_cmd_line_argument("d", d, defaults.d);
    cmd.get_cmd_line_argument("iterations", iterations, defaults.iterations);
    cmd.get_cmd_line_argument("warmup", warmup, defaults.warmup);
    cmd.get_cmd_line_argument("seed", seed, defaults.seed);
    verbose = cmd.check_cmd_line_flag("verbose");

    std::string mask;
    cmd.get_cmd_line_argument<std::string>("mask", mask, "");
    if (mask == "causal") {
      causal = true;
      residual = false;
    } else if (mask == "residual") {
      causal = false;
      residual = true;
    } else {
      causal = false;
      residual = false;
    }
  }

  std::ostream& print_usage(std::ostream& out) const {
    out
      << "fmha_reference_bench\n\n"
      << "Options:\n"
      << "  --help                      Print this message\n"
      << "  --b=<int>                   Batch size\n"
      << "  --h=<int>                   Number of heads\n"
      << "  --q=<int>                   Sequence length of Q\n"
      << "  --k=<int>                   Sequence length of K/V\n"
      << "  --d=<int>                   Head dimension\n"
      << "  --iterations=<int>          Timed iterations\n"
      << "  --warmup=<int>              Warmup iterations\n"
      << "  --seed=<int>                RNG seed\n"
      << "  --mask=<no|causal|residual> Attention mask mode\n"
      << "  --verbose                   Print extra runtime info\n";
    return out;
  }
};

template <class Element>
bool initialize_block(cutlass::DeviceAllocation<Element>& block, uint64_t seed) {
  cutlass::reference::device::BlockFillRandomGaussian(
      block.get(), block.size(), seed, Element(0), Element(1));
  return true;
}

template <class Element>
struct BenchRunner {
  using ElementAccumulator = float;
  using ProblemShape = cute::tuple<int, int, int, int, int>;

  using StrideQ = cute::tuple<int, _1, cute::tuple<int, int>>;
  using StrideK = cute::tuple<int, _1, cute::tuple<int, int>>;
  using StrideV = cute::tuple<int, _1, cute::tuple<int, int>>;
  using StrideO = cute::tuple<int, _1, cute::tuple<int, int>>;
  using StrideLSE = cute::tuple<_1, cute::tuple<int, int>>;

  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;
  StrideLSE stride_LSE;

  cutlass::DeviceAllocation<Element> block_Q;
  cutlass::DeviceAllocation<Element> block_K;
  cutlass::DeviceAllocation<Element> block_V;
  cutlass::DeviceAllocation<Element> block_O;
  cutlass::DeviceAllocation<ElementAccumulator> block_LSE;

  void initialize_stride(cute::tuple<int, int, int> const& shape, StrideLSE& stride) {
    auto [B, H, Q] = shape;
    stride = make_stride(_1{}, make_stride(H * Q, Q));
  }

  template <class Stride>
  void initialize_stride(cute::tuple<int, int, int, int> const& shape, Stride& stride) {
    auto [B, H, Q, D] = shape;
    stride = make_stride(D, _1{}, make_stride(H * Q * D, Q * D));
  }

  void initialize(ProblemShape const& problem) {
    auto [B, H, Q, K, D] = problem;
    D = cutlass::round_up(D, 8);

    auto shape_QO = make_shape(B, H, Q, D);
    auto shape_KV = make_shape(B, H, K, D);
    auto shape_LSE = make_shape(B, H, Q);

    initialize_stride(shape_QO, stride_Q);
    initialize_stride(shape_KV, stride_K);
    initialize_stride(shape_KV, stride_V);
    initialize_stride(shape_QO, stride_O);
    initialize_stride(shape_LSE, stride_LSE);

    block_Q.reset(size(shape_QO));
    block_K.reset(size(shape_KV));
    block_V.reset(size(shape_KV));
    block_O.reset(size(shape_QO));
    block_LSE.reset(size(shape_LSE));
  }

  template <class Fusion>
  cudaError_t run(ProblemShape const& problem, Fusion fusion, Options const& options, float& runtime_ms) {
    auto [B, H, Q, K, D] = problem;

    Tensor mQ = make_tensor(make_gmem_ptr(block_Q.get()),
      make_shape(Q, D, make_shape(B, H)), stride_Q);
    Tensor mK = make_tensor(make_gmem_ptr(block_K.get()),
      make_shape(K, D, make_shape(B, H)), stride_K);
    Tensor mV = make_tensor(make_gmem_ptr(block_V.get()),
      make_shape(K, D, make_shape(B, H)), stride_V);
    Tensor mO = make_tensor(make_gmem_ptr(block_O.get()),
      make_shape(Q, D, make_shape(B, H)), stride_O);
    Tensor mLSE = make_tensor(make_gmem_ptr(block_LSE.get()),
      make_shape(Q, make_shape(B, H)), stride_LSE);

    for (int i = 0; i < options.warmup; ++i) {
      fmha_reference(problem, mQ, mK, mV, mO, mLSE, fusion);
    }

    cudaError_t result = cudaDeviceSynchronize();
    if (result != cudaSuccess) {
      return result;
    }

    cudaEvent_t start, stop;
    result = cudaEventCreate(&start);
    if (result != cudaSuccess) {
      return result;
    }
    result = cudaEventCreate(&stop);
    if (result != cudaSuccess) {
      cudaEventDestroy(start);
      return result;
    }

    result = cudaEventRecord(start);
    if (result == cudaSuccess) {
      for (int i = 0; i < options.iterations; ++i) {
        fmha_reference(problem, mQ, mK, mV, mO, mLSE, fusion);
      }
      result = cudaEventRecord(stop);
    }

    if (result == cudaSuccess) {
      result = cudaEventSynchronize(stop);
    }
    if (result == cudaSuccess) {
      result = cudaEventElapsedTime(&runtime_ms, start, stop);
      runtime_ms /= static_cast<float>(options.iterations);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return result;
  }
};

template <class Fusion>
int run_with_fusion(Options const& options, Fusion fusion, char const* fusion_name) {
  using Element = cutlass::half_t;
  using Runner = BenchRunner<Element>;
  using ProblemShape = typename Runner::ProblemShape;

  ProblemShape problem{options.b, options.h, options.q, options.k, options.d};
  Runner runner;
  runner.initialize(problem);

  initialize_block(runner.block_Q, options.seed + 1);
  initialize_block(runner.block_K, options.seed + 2);
  initialize_block(runner.block_V, options.seed + 3);

  float runtime_ms = 0.0f;
  cudaError_t result = runner.run(problem, fusion, options, runtime_ms);
  if (result != cudaSuccess) {
    std::cerr << "Benchmark failed: " << cudaGetErrorString(result) << std::endl;
    return 1;
  }

  double flops = 4.0;
  if constexpr (std::is_same_v<Fusion, CausalFusion>) {
    flops *= 0.5;
  }
  flops *= static_cast<double>(options.b);
  flops *= static_cast<double>(options.h);
  flops *= static_cast<double>(options.q);
  flops *= static_cast<double>(options.k);
  flops *= static_cast<double>(options.d);

  double tflops = flops * 1e-12 / (static_cast<double>(runtime_ms) * 1e-3);
  size_t q_elems = static_cast<size_t>(options.b) * options.h * options.q * cutlass::round_up(options.d, 8);
  size_t kv_elems = static_cast<size_t>(options.b) * options.h * options.k * cutlass::round_up(options.d, 8);
  size_t lse_elems = static_cast<size_t>(options.b) * options.h * options.q;
  double bytes = static_cast<double>(
      (q_elems + kv_elems + kv_elems + q_elems) * sizeof(Element) +
      lse_elems * sizeof(float));
  double bandwidth = bytes * 1e-9 / (static_cast<double>(runtime_ms) * 1e-3);

  std::cout << "fmha_reference benchmark\n";
  std::cout << "  mask        : " << fusion_name << "\n";
  std::cout << "  shape       : B=" << options.b
            << ", H=" << options.h
            << ", Q=" << options.q
            << ", K=" << options.k
            << ", D=" << options.d << "\n";
  std::cout << "  iterations  : " << options.iterations
            << " (warmup=" << options.warmup << ")\n";
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "  runtime_ms  : " << runtime_ms << "\n";
  std::cout << "  tflops      : " << tflops << "\n";
  std::cout << "  gb_per_s    : " << bandwidth << "\n";

  if (options.verbose) {
    std::cout << "  shared_mem  : " << (options.k * static_cast<int>(sizeof(Element))) << " bytes\n";
  }

  return 0;
}

int main(int argc, char const** argv) {
  Options options;
  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout);
    return 0;
  }

  int device_count = 0;
  cudaError_t result = cudaGetDeviceCount(&device_count);
  if (result != cudaSuccess || device_count == 0) {
    std::cerr << "No CUDA device available." << std::endl;
    return 1;
  }

  if (options.iterations <= 0 || options.warmup < 0 ||
      options.b <= 0 || options.h <= 0 || options.q <= 0 ||
      options.k <= 0 || options.d <= 0) {
    std::cerr << "All shape values must be positive, iterations > 0, warmup >= 0." << std::endl;
    return 1;
  }

  if (options.causal) {
    return run_with_fusion(options, CausalFusion{}, "causal");
  }
  if (options.residual) {
    return run_with_fusion(options, ResidualFusion{}, "residual");
  }
  return run_with_fusion(options, DefaultFusion{}, "no");
}
