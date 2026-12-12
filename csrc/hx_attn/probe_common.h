// Attention probe module (diagnostic only): kernels and launchers shared by probe_*.cu. See attn_probe.h.
#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "flash.h"
#include "flash_fwd_kernel.h"   // FA2 2.7.4 helpers (get_lse_tile), as hx_api.cu
#include "hx_fwd_kernel.h"     // includes attn_probe.h

namespace F = FLASH_NAMESPACE;
using PKT = hx::Hx_fwd_traits<256, 128, 64, 8, 4, cutlass::bfloat16_t>;   // the A100 tile of HX-PV2
using PKTRef = typename PKT::Base;                                          // FA2 2.7.4's hd256 SM80 traits

template <typename KT, bool Is_causal, int P>
__global__ void __launch_bounds__(KT::kNWarps * 32, 1) fa2_probe_kernel(F::Flash_fwd_params params) {
    probe::fa2_1rowblock<KT, Is_causal, /*Is_even_MN=*/false, /*Is_even_K=*/true, P>(params, blockIdx.y, blockIdx.z, blockIdx.x);
}
template <typename KT, bool Is_causal, int P>
__global__ void __launch_bounds__(KT::kNWarps * 32, 1) hx_probe_kernel(F::Flash_fwd_params params) {
    hx::compute_attn_1rowblock_pv2<KT, Is_causal, /*Is_even_MN=*/false, /*Is_even_K=*/true, P>(params, blockIdx.y, blockIdx.z, blockIdx.x);
}

template <typename Traits, typename Kernel>
static void probe_launch(Kernel kernel, size_t smem, F::Flash_fwd_params &params, cudaStream_t stream) {
    const int num_m_block = (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<grid, Traits::kNWarps * 32, smem, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define PROBE_FA2(C, PV) case PV: probe_launch<PKTRef>(&fa2_probe_kernel<PKTRef, C, PV>, PKTRef::kSmemSize, params, stream); return true;
#define PROBE_HX(C, PV)  case PV: probe_launch<PKT>(&hx_probe_kernel<PKT, C, PV>, PKT::kSmemSize, params, stream); return true;

bool launch_fa2_a(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream);
bool launch_fa2_b(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream);
bool launch_hx(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream);
