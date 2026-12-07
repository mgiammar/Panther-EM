/* lean_irfft_emit.cu
 *
 * Torch binding of the emitting lean kernel (lean_irfft_stats.cuh, EMIT = true): the
 * statistics kernel that also appends every correlation >= a per-pixel floor to a
 * device-side sink. Bound in lean_irfft_stats.cu's module.
 */

#include "lean_binding.cuh"

/**
 * lean_irfft_stats_transposed accumulating into `outs` = [corr_sum, corr_sum2,
 * best_packed] (required here), plus emission:
 *   floor       (P,) float32: pixel p's records are its correlations >= floor[p]
 *               (+inf or NaN: none);
 *   sink        int64 (4,) device words [count, capacity, keys_ptr, values_ptr]
 *               (lean::EmitSink): each record takes slot atomicAdd(count, 1); slots
 *               < capacity store key (row_offset + p) << 32 | (hyp_offset + q) *
 *               num_psi + psi (psi in irfft order, not reversed) and the value. count
 *               keeps counting past capacity: count > capacity after the batch means
 *               records were dropped and the batch must be redone with larger buffers;
 *   row_offset  added to p in every key (the sub-batch's first row in its block).
 * The moments and the packed maximum are the plain kernel's, bit for bit.
 */
std::vector<torch::Tensor> lean_irfft_emit_transposed(torch::Tensor c, int64_t num_psi,
                                                      int64_t hyp_offset,
                                                      std::vector<torch::Tensor> outs,
                                                      torch::Tensor floor, torch::Tensor sink,
                                                      int64_t row_offset) {
  TORCH_CHECK(outs.size() == 3,
              "emission accumulates into outs = [corr_sum, corr_sum2, best_packed]");
  const c10::cuda::CUDAGuard device_guard(c.device());
  const lean_binding::Launch L = lean_binding::prepare(c, num_psi, hyp_offset, outs);
  TORCH_CHECK(floor.device() == c.device() && floor.dtype() == torch::kFloat32 &&
                  floor.is_contiguous() && floor.numel() == L.p_total,
              "floor must be a contiguous (P,) float32 tensor on c's device");
  TORCH_CHECK(sink.device() == c.device() && sink.dtype() == torch::kInt64 &&
                  sink.is_contiguous() && sink.numel() == 4,
              "sink must be a contiguous (4,) int64 tensor on c's device");
  TORCH_CHECK(row_offset >= 0 &&
                  row_offset + static_cast<int64_t>(L.p_total) <= (int64_t(1) << 32),
              "row_offset + P must fit in 32 bits");
  lean::EmitArgs emit;
  emit.floor = floor.data_ptr<float>();
  emit.sink = reinterpret_cast<lean::EmitSink*>(sink.data_ptr<int64_t>());
  emit.row_offset = static_cast<unsigned>(row_offset);
  lean_binding::dispatch<true>(c, L, emit, "lean_irfft_emit_transposed");
  return {L.s1, L.s2, L.packed};
}
