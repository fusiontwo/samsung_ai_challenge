// HX-PV2 attention: host wrapper (varlen, non-paged, bf16, head dim 256), torch extension.
// Parameter setup follows FlashAttention-2 v2.7.4 flash_api.cpp (set_params_fprop, mha_varlen_fwd), BSD-3-Clause.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>

#include "flash.h"
#include "flash_fwd_kernel.h"   // unmodified FA2 2.7.4: the reference with the same traits and compile flags
#include "hx_fwd_kernel.h"

namespace F = FLASH_NAMESPACE;

// HX_BM / HX_BN / HX_WARPS / HX_WM select the tile at build time (A100 default: 128 x 64, 8 warps, PV 4 x 2).
#ifndef HX_BM
#define HX_BM 128
#endif
#ifndef HX_BN
#define HX_BN 64
#endif
#ifndef HX_WARPS
#define HX_WARPS 8
#endif
#ifndef HX_WM
#define HX_WM 4
#endif

using KT = hx::Hx_fwd_traits<256, HX_BM, HX_BN, HX_WARPS, HX_WM, cutlass::bfloat16_t>;
using KTRef = typename KT::Base;

// FA2's own kernel body (compute_attn: m_block = blockIdx.x, bidb = blockIdx.y, bidh = blockIdx.z), no dropout,
// no local window, no alibi, no softcap, no returned softmax: the configuration vLLM's varlen prefill call uses.
template <typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K>
__global__ void __launch_bounds__(Kernel_traits::kNWarps * 32, 1) ref_fwd_kernel(F::Flash_fwd_params params) {
    F::compute_attn<Kernel_traits, false, Is_causal, false, false, Is_even_MN, Is_even_K, false, false>(params);
}

template <typename Traits, typename Kernel>
static void launch_kernel(Kernel kernel, size_t smem, F::Flash_fwd_params &params, cudaStream_t stream) {
    const int num_m_block = (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    if (smem >= 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    kernel<<<grid, Traits::kNWarps * 32, smem, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// varlen: never Is_even_MN (as FA2's varlen dispatch); head dim 256 == d: Is_even_K
template <bool Is_causal>
static void launch(F::Flash_fwd_params &params, cudaStream_t stream, bool reference) {
    if (reference) {
        launch_kernel<KTRef>(&ref_fwd_kernel<KTRef, Is_causal, false, true>, KTRef::kSmemSize, params, stream);
    } else {
        launch_kernel<KT>(&hx::hx_fwd_kernel<KT, Is_causal, false, true>, KT::kSmemSize, params, stream);
    }
}

// q [total_q, h, 256], k/v [total_k, h_k, 256] (bf16, last dim contiguous), cu_seqlens int32 [b + 1],
// out [total_q, h, 256] bf16, lse [h, total_q] fp32 (FA2's unpadded LSE layout).
void fwd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse, at::Tensor cu_q, at::Tensor cu_k,
         int64_t max_q, int64_t max_k, double softmax_scale, bool causal, bool reference) {
    TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == q.dtype() && v.dtype() == q.dtype() && out.dtype() == q.dtype());
    TORCH_CHECK(q.size(-1) == 256 && k.size(-1) == 256 && v.size(-1) == 256, "head dim 256 only");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1 && out.stride(-1) == 1);
    TORCH_CHECK(cu_q.dtype() == torch::kInt32 && cu_k.dtype() == torch::kInt32);
    TORCH_CHECK(lse.dtype() == torch::kFloat32 && lse.is_contiguous());
    at::cuda::CUDAGuard guard{q.device()};
    const int b = cu_q.numel() - 1;
    const int h = q.size(1), h_k = k.size(1), total_q = q.size(0);
    TORCH_CHECK(h % h_k == 0);
    TORCH_CHECK(lse.size(0) == h && lse.size(1) == total_q);

    F::Flash_fwd_params params = {};
    params.is_bf16 = true;
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.q_row_stride = q.stride(-3);
    params.k_row_stride = k.stride(-3);
    params.v_row_stride = v.stride(-3);
    params.q_head_stride = q.stride(-2);
    params.k_head_stride = k.stride(-2);
    params.v_head_stride = v.stride(-2);
    params.o_ptr = out.data_ptr();
    params.o_row_stride = out.stride(-3);
    params.o_head_stride = out.stride(-2);
    params.cu_seqlens_q = static_cast<int *>(cu_q.data_ptr());
    params.cu_seqlens_k = static_cast<int *>(cu_k.data_ptr());
    params.seqused_k = nullptr;
    params.p_ptr = nullptr;
    params.softmax_lse_ptr = lse.data_ptr();
    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.h_h_k_ratio = h / h_k;
    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    params.seqlen_q = max_q;
    params.seqlen_k = max_k;
    params.seqlen_q_rounded = round_multiple(max_q, 128);
    params.seqlen_k_rounded = round_multiple(max_k, 128);
    params.d = 256;
    params.d_rounded = 256;
    params.total_q = total_q;
    params.softcap = 0.f;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = softmax_scale;
    params.is_causal = causal;
    params.window_size_left = causal ? max_k : -1;
    params.window_size_right = causal ? 0 : -1;
    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = true;
    params.seqlenq_ngroups_swapped = false;
    params.alibi_slopes_ptr = nullptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (causal) launch<true>(params, stream, reference); else launch<false>(params, stream, reference);
}

std::vector<int64_t> config() {
    return {KT::kBlockM, KT::kBlockN, KT::kNWarps, KT::kWarpsM_PV, (int64_t)KT::kSmemSize, (int64_t)KTRef::kSmemSize};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd, "HX-PV2 (reference=False) or unmodified FA2 2.7.4 (reference=True) varlen forward, bf16, hd256");
    m.def("config", &config, "[BM, BN, warps, PV warps along M, HX smem bytes, FA2 smem bytes]");
}
