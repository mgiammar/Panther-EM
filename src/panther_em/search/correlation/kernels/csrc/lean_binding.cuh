/* lean_binding.cuh -- host-side glue shared by the torch bindings of the lean kernel:
 * argument checks, the caller-owned running state and the (n_psi, dtype) dispatch.
 *
 * lean_irfft_stats.cu binds the statistics kernel (EMIT = false) and the module;
 * lean_irfft_emit.cu binds the emitting kernel (EMIT = true). Two translation units so
 * the two families of instantiations compile in parallel.
 */
#pragma once

#include <cstring>

#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/complex.h>
#include <torch/extension.h>

#include "lean_irfft_stats.cuh"

namespace lean_binding {

// Packed (sortable(-inf), 0): the value best_packed is pre-filled with. The sortable
// map flips every bit of a negative float, so -inf (0xFF800000) maps to 0x007FFFFF.
inline int64_t sentinel_packed_i64() {
  const unsigned int bits = 0xFF800000u;  // -inf
  const unsigned int sortable = bits ^ 0xFFFFFFFFu;
  const unsigned long long packed = static_cast<unsigned long long>(sortable) << 32;
  int64_t out;
  std::memcpy(&out, &packed, sizeof(out));
  return out;
}

// One launch's validated shapes and its (s1, s2, argmax_packed) state.
struct Launch {
  torch::Tensor s1, s2, packed;
  unsigned num_freq = 0, p_total = 0, q_total = 0, hyp_offset = 0;
  unsigned r = 0;  // num_psi / 64
  bool is_c64 = false;
};

// Validate the spectrum and the running state (or allocate fresh state when `outs` is
// empty). The caller holds a CUDAGuard on c's device.
inline Launch prepare(const torch::Tensor& c, int64_t num_psi, int64_t hyp_offset,
                      const std::vector<torch::Tensor>& outs) {
  TORCH_CHECK(c.is_cuda(), "c must be CUDA");
  TORCH_CHECK(c.dim() == 3, "c must be (NumFreq, P, Q) [or (NumFreq, P, 2Q) float16]");
  TORCH_CHECK(c.is_contiguous(),
              "c must be (NumFreq,P,Q)-contiguous; this entry point exists to avoid "
              "a copy");
  TORCH_CHECK(num_psi == 128 || num_psi == 256 || num_psi == 512,
              "lean_irfft_stats_transposed supports num_psi in {128, 256, 512}, got ",
              num_psi);
  const bool is_c64 = c.dtype() == torch::kComplexFloat;
  const bool is_c32 = c.dtype() == torch::kComplexHalf;
  const bool is_f16 = c.dtype() == torch::kFloat16;
  TORCH_CHECK(is_c64 || is_c32 || is_f16,
              "c must be complex64, complex32 or float16 (interleaved pairs)");
  if (is_f16)
    TORCH_CHECK(c.size(2) % 2 == 0, "float16 input must be (NumFreq, P, 2Q)");

  Launch L;
  L.is_c64 = is_c64;
  L.r = static_cast<unsigned>(num_psi) / 64;
  L.num_freq = static_cast<unsigned>(c.size(0));
  L.p_total = static_cast<unsigned>(c.size(1));
  L.q_total = static_cast<unsigned>(is_f16 ? c.size(2) / 2 : c.size(2));
  TORCH_CHECK(L.num_freq >= 1 && L.num_freq <= static_cast<unsigned>(num_psi / 2 + 1),
              "lean_irfft_stats_transposed supports NumFreq in [1, num_psi/2 + 1], got ",
              L.num_freq, " at num_psi=", num_psi);
  TORCH_CHECK(hyp_offset >= 0 &&
                  (hyp_offset + static_cast<int64_t>(L.q_total)) * num_psi <
                      (int64_t(1) << 32),
              "(hyp_offset + Q) * num_psi must fit in 32 bits");
  L.hyp_offset = static_cast<unsigned>(hyp_offset);

  if (outs.size() == 3) {
    L.s1 = outs[0]; L.s2 = outs[1]; L.packed = outs[2];
    TORCH_CHECK(L.s1.dtype() == torch::kFloat32 && L.s2.dtype() == torch::kFloat32 &&
                    L.packed.dtype() == torch::kInt64,
                "outs must be (float32, float32, int64)");
    TORCH_CHECK(L.s1.numel() == L.p_total && L.s2.numel() == L.p_total &&
                    L.packed.numel() == L.p_total,
                "outs must each have P elements");
    TORCH_CHECK(L.s1.is_contiguous() && L.s2.is_contiguous() && L.packed.is_contiguous(),
                "outs must be contiguous");
    TORCH_CHECK(L.s1.device() == c.device() && L.s2.device() == c.device() &&
                    L.packed.device() == c.device(),
                "outs must be on c's device");
  } else {
    TORCH_CHECK(outs.empty(), "outs must be empty or [s1, s2, argmax_packed]");
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(c.device());
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(c.device());
    L.s1 = torch::zeros({L.p_total}, opts_f32);
    L.s2 = torch::zeros({L.p_total}, opts_f32);
    L.packed = torch::full({L.p_total}, sentinel_packed_i64(), opts_i64);
  }
  return L;
}

// Launch the kernel for L's (n_psi, input dtype) on the current stream.
template <bool EMIT>
inline void dispatch(const torch::Tensor& c, const Launch& L, lean::EmitArgs emit,
                     const char* name) {
  float* s1 = L.s1.data_ptr<float>();
  float* s2 = L.s2.data_ptr<float>();
  auto* pk = reinterpret_cast<unsigned long long*>(L.packed.data_ptr<int64_t>());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const unsigned F = L.num_freq, P = L.p_total, Q = L.q_total, off = L.hyp_offset;
  if (L.is_c64) {
    const auto* ptr = reinterpret_cast<const float2*>(c.data_ptr<c10::complex<float>>());
    if (L.r == 8)
      lean::launch_lean_transposed<8, float2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
    else if (L.r == 4)
      lean::launch_lean_transposed<4, float2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
    else
      lean::launch_lean_transposed<2, float2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
  } else {
    const auto* ptr = reinterpret_cast<const __half2*>(c.data_ptr());
    if (L.r == 8)
      lean::launch_lean_transposed<8, __half2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
    else if (L.r == 4)
      lean::launch_lean_transposed<4, __half2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
    else
      lean::launch_lean_transposed<2, __half2, EMIT>(ptr, s1, s2, pk, F, P, Q, off, stream, emit);
  }
  auto launch_err = cudaGetLastError();
  TORCH_CHECK(launch_err == cudaSuccess, name, " launch failed: ",
              cudaGetErrorString(launch_err));
}

}  // namespace lean_binding

// Defined in lean_irfft_emit.cu, bound in lean_irfft_stats.cu's module.
std::vector<torch::Tensor> lean_irfft_emit_transposed(torch::Tensor c, int64_t num_psi,
                                                      int64_t hyp_offset,
                                                      std::vector<torch::Tensor> outs,
                                                      torch::Tensor floor, torch::Tensor sink,
                                                      int64_t row_offset);
