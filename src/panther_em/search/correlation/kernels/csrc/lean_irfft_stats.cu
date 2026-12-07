/* lean_irfft_stats.cu
 *
 * Torch binding for the register-resident fused (frequency-padded inverse real FFT)
 * + (Parseval moments) + (max/argmax) kernel in lean_irfft_stats.cuh, and the module
 * (which also binds the emitting variant from lean_irfft_emit.cu).
 *
 * Returns raw (s1, s2, argmax_packed); the packed (sortable value, index) maximum is
 * decoded in Python (packed.py) with ordinary vectorized bitwise tensor ops, a
 * P-sized elementwise op not worth a dedicated kernel.
 */

#include "lean_binding.cuh"

/**
 * Register-resident fused psi-recovery + statistics for the GEMM's native
 * (NumFreq, P, Q) layout -- see lean_irfft_stats.cuh. Returns raw (s1, s2,
 * argmax_packed) (decoded in Python), and:
 *   - accepts complex64 (NumFreq, P, Q) OR complex32/float16 input: a complex32
 *     (chalf) tensor of shape (NumFreq, P, Q), or an equivalent float16 tensor of
 *     shape (NumFreq, P, 2Q) holding interleaved (re, im) pairs -- the layout the
 *     fp16 real-valued "4M" contraction in FeatureTiling.run produces directly;
 *   - any NumFreq in [1, num_psi/2 + 1] (runtime; bins above 64 fold onto the
 *     64-point transform exactly, the Nyquist bin is handled), num_psi in {128, 256, 512};
 *   - can accumulate straight into a caller-owned running state: pass `outs` =
 *     [corr_sum (P,) f32, corr_sum2 (P,) f32, best_packed (P,) i64] and the batch's
 *     global starting hypothesis index `hyp_offset`. s1/s2 are atomically added to
 *     the sums and the packed (value, (hyp_offset + q) * num_psi + psi) max is
 *     atomically merged into best_packed, so a whole stage of hypothesis batches
 *     reduces to the running state with no per-batch decode/accumulate kernels.
 *     With `outs` empty, fresh zero / sentinel-filled outputs are returned as usual.
 * DRAM-bandwidth bound.
 */
std::vector<torch::Tensor>
lean_irfft_stats_transposed(torch::Tensor c, int64_t num_psi, int64_t hyp_offset,
                            std::vector<torch::Tensor> outs) {
  const c10::cuda::CUDAGuard device_guard(c.device());
  const lean_binding::Launch L = lean_binding::prepare(c, num_psi, hyp_offset, outs);
  lean_binding::dispatch<false>(c, L, lean::EmitArgs{}, "lean_irfft_stats_transposed");
  return {L.s1, L.s2, L.packed};
}

int64_t lean_sentinel_packed() { return lean_binding::sentinel_packed_i64(); }

/**
 * On-device check of the generated unnormalized inverse DFTs (lean_fft_gen.cuh):
 * x complex64 (B, N), N in {64, 128, 256} -> IDFT_N(x) * N per row (matches
 * torch.fft.ifft(x, norm="forward")). Test/validation entry point only.
 */
torch::Tensor lean_debug_ifft(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kComplexFloat && x.dim() == 2,
              "x must be complex64 (B, N)");
  const c10::cuda::CUDAGuard device_guard(x.device());
  x = x.contiguous();
  const auto batch = static_cast<unsigned int>(x.size(0));
  const auto n = x.size(1);
  TORCH_CHECK(n == 64 || n == 128 || n == 256, "N must be 64, 128 or 256");
  torch::Tensor out = torch::empty_like(x);
  const float2 *in_ptr = reinterpret_cast<const float2 *>(x.data_ptr<c10::complex<float>>());
  float2 *out_ptr = reinterpret_cast<float2 *>(out.data_ptr<c10::complex<float>>());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const unsigned int blocks = (batch + 127) / 128;
  if (n == 64)
    lean::lean_debug_ifft_kernel<64><<<blocks, 128, 0, stream>>>(in_ptr, out_ptr, batch);
  else if (n == 128)
    lean::lean_debug_ifft_kernel<128><<<blocks, 128, 0, stream>>>(in_ptr, out_ptr, batch);
  else
    lean::lean_debug_ifft_kernel<256><<<blocks, 128, 0, stream>>>(in_ptr, out_ptr, batch);
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "lean_debug_ifft launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() =
      "Register-resident fused frequency-padded inverse real FFT + Parseval moments "
      "+ max/argmax";
  m.def("lean_irfft_stats_transposed", &lean_irfft_stats_transposed,
        "Register-resident kernel for (NumFreq, P, Q) complex64/complex32/"
        "float16-pairs input, num_psi in {128, 256, 512}; optionally accumulates into "
        "caller-owned [corr_sum, corr_sum2, best_packed] with a global hyp_offset",
        pybind11::arg("c"), pybind11::arg("num_psi"), pybind11::arg("hyp_offset") = 0,
        pybind11::arg("outs") = std::vector<torch::Tensor>{});
  m.def("lean_irfft_emit_transposed", &lean_irfft_emit_transposed,
        "lean_irfft_stats_transposed into caller-owned [corr_sum, corr_sum2, "
        "best_packed] that also appends every correlation >= floor[p] to a device-side "
        "sink (int64 [count, capacity, keys_ptr, values_ptr]); see lean_irfft_emit.cu",
        pybind11::arg("c"), pybind11::arg("num_psi"), pybind11::arg("hyp_offset"),
        pybind11::arg("outs"), pybind11::arg("floor"), pybind11::arg("sink"),
        pybind11::arg("row_offset") = 0);
  m.def("lean_debug_ifft", &lean_debug_ifft,
        "Test entry: unnormalized inverse DFT (N=64, 128 or 256) of complex64 (B, N) rows via "
        "the generated register-resident transforms",
        pybind11::arg("x"));
  m.def("lean_sentinel_packed", &lean_sentinel_packed,
        "int64 bit pattern of the packed (-inf, 0) sentinel best_packed is pre-filled "
        "with");
}
