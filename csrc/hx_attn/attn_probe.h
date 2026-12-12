/******************************************************************************
 * Attention probes (diagnostic only, never in a serving path): FA2 2.7.4's hd256 forward main loop with compile-time
 * switches, per-warp phase timers and per-CTA records, to explain where the A100 cycles of one 64-key block go.
 *
 * Derived from FlashAttention-2 v2.7.4 (Tri Dao, BSD-3-Clause, csrc/flash_attn/src/flash_fwd_kernel.h,
 * compute_attn_1rowblock), reduced to the configuration vLLM's varlen prefill call uses (no dropout, alibi, local
 * window, softcap or returned softmax; Q not in registers; Q and K not sharing smem).
 *
 * Probe bits (results of every bit except TIMER are WRONG by design: they remove work to measure its cost):
 *   TIMER   per-warp clock() laps per phase into shared memory (atomic add by lane 0), per-CTA SM id and globaltimer
 *   NOEXP   softmax replaced by one multiply (no row max, exp2, row sum, acc_o rescale)
 *   NOQK    QK^T mma and its K ldmatrix removed (K still loaded from global)
 *   NOPV    PV mma and its V ldmatrix removed (V still loaded from global)
 *   NOGMEM  no K / V global->shared copies inside the loop (the first K tile and the first V tile only)
 *   BAR3    one extra __syncthreads between softmax and PV (HX-PV2's lock step without its other changes)
 *   NOLDSM  QK and PV mma on fragments loaded once per gemm (k-slice 0 reused): mma without shared-memory operand traffic
 *   NOBAR3  (HX-PV2 only) its barrier between the P store and PV removed: a race, timing only
 *   NORESCALE (HX-PV2 only) the acc_o rescale by the row factors before PV removed
 *   PSTORE  (FA2, HX traits for the smem) P also stored to shared memory + one barrier, PV still from registers:
 *           HX-PV2's P round trip without its 4 x 2 PV
 *   HALFK   (FA2) QK loads K fragments only on even k steps and reuses them on odd steps: -128 KB of ldmatrix per block
 *           (-20 % of the shared-memory traffic) with the copies and the softmax intact; timing only, wrong output
 *   HALFV   (FA2) the same for V in PV (-128 KB)
 *   COUNT   (with LAZYRS) per warp: rescale calls, warp-uniform skips, lanes whose own factors were all 1.0 (summed
 *           over the 32 lanes): written to the record as [warp][0..2] instead of phase times
 *   LAZYRS  (FA2) exact candidate, output kept: FA2's softmax_rescale_o, but the acc_o multiply is skipped when every
 *           row factor of the warp is exactly 1.0 (row max unchanged): x * 1.0f == x except for a denormal accumulator
 *           under FTZ, so the result is meant to stay bit-identical (checked against vLLM's FA2)
 * Phases (cycles, lane 0 of every warp): 0 top barrier (K landed, previous PV done), 1 V copy issue + QK, 2 second
 * barrier (V landed, QK done everywhere), 3 K copy issue + mask + softmax + convert, 4 PV (HX: rescale + PV),
 * 5 HX P / row-factor store, 6 HX third barrier, 7 epilogue.
 ******************************************************************************/
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include "namespace_config.h"
#include "block_info.h"
#include "kernel_traits.h"
#include "utils.h"
#include "softmax.h"
#include "mask.h"

namespace probe {

using namespace cute;
namespace F = FLASH_NAMESPACE;

enum : int { TIMER = 1, NOEXP = 2, NOQK = 4, NOPV = 8, NOGMEM = 16, BAR3 = 32, NOLDSM = 64, NOBAR3 = 128, NORESCALE = 256,
             PSTORE = 512, LAZYRS = 1024, HALFK = 2048, HALFV = 4096, COUNT = 8192 };
constexpr int kPhases = 8;
constexpr int kHdr = 4;   // per CTA: smid, globaltimer start, globaltimer end, KV blocks

__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r;
}
__device__ __forceinline__ unsigned clk() { unsigned r; asm volatile("mov.u32 %0, %%clock;" : "=r"(r) :: "memory"); return r; }

// out (int64): [cta][kHdr + kNWarps * kPhases]
template <int P, int kNWarps>
struct Rec {
    unsigned t = 0;
    unsigned *acc = nullptr;    // this warp's phase counters
    unsigned *base = nullptr;   // the CTA's counters [warp][phase]
    __device__ __forceinline__ void init(unsigned *s) {
        if constexpr (P & TIMER) {
            base = s;
            acc = s + (threadIdx.x / 32) * kPhases;
            if (threadIdx.x < kNWarps * kPhases) { s[threadIdx.x] = 0; }
            t = clk();
        }
    }
    __device__ __forceinline__ void lap(int ph) {
        if constexpr (P & TIMER) {
            unsigned now = clk();
            if ((threadIdx.x & 31) == 0) { atomicAdd(acc + ph, now - t); }
            t = now;
        }
    }
};

__device__ __forceinline__ long long cta_linear() {
    return blockIdx.x + (long long)gridDim.x * (blockIdx.y + (long long)gridDim.y * blockIdx.z);
}

// gemm with operands loaded once (k-slice 0 reused for every k step): mma issue without smem operand traffic
template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4, typename TiledMma,
          typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_once(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsA,
                                          Tensor4 const &tCsB, TiledMma tiled_mma, TiledCopyA smem_tiled_copy_A,
                                          TiledCopyB smem_tiled_copy_B, ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) { cute::gemm(tiled_mma, tCrA(_, _, _0{}), tCrB(_, _, _0{}), acc); }
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename TiledMma,
          typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs_once(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsB,
                                             TiledMma tiled_mma, TiledCopy smem_tiled_copy_B, ThrCopy smem_thr_copy_B) {
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) { cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, _0{}), acc); }
}

// FA2's gemm / gemm_rs with the B fragment loaded only on even k steps (odd steps reuse it): smem-byte sensitivity probe
template <bool A_in_regs, typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
          typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm_halfb(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsA,
                                           Tensor4 const &tCsB, TiledMma tiled_mma, TiledCopyA smem_tiled_copy_A,
                                           TiledCopyB smem_tiled_copy_B, ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
            if ((i + 1) % 2 == 0) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i - (i % 2)), acc);
    }
}

template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename TiledMma,
          typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs_halfb(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsB,
                                              TiledMma tiled_mma, TiledCopy smem_tiled_copy_B, ThrCopy smem_thr_copy_B) {
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1 && (i + 1) % 2 == 0) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i - (i % 2)), acc);
    }
}

// FA2 2.7.4 Softmax::softmax_rescale_o (Is_first = false) with the acc_o rescale skipped when all factors are 1.0
template <bool Check_inf, bool kCount, typename SoftmaxT, typename Tensor0, typename Tensor1>
__forceinline__ __device__ void lazy_rescale_o(SoftmaxT &sm, Tensor0 &acc_s, Tensor1 &acc_o, float softmax_scale_log2,
                                               unsigned (&cnt)[3]) {
    Tensor scores = make_tensor(acc_s.data(), F::convert_layout_acc_rowcol(acc_s.layout()));
    Tensor scores_max_prev = make_fragment_like(sm.row_max);
    cute::copy(sm.row_max, scores_max_prev);
    F::template reduce_max</*zero_init=*/false>(scores, sm.row_max);
    Tensor acc_o_rowcol = make_tensor(acc_o.data(), F::convert_layout_acc_rowcol(acc_o.layout()));
    float sc[decltype(size(sm.row_max))::value];
    bool all_one = true;
    #pragma unroll
    for (int mi = 0; mi < size(sm.row_max); ++mi) {
        float cur = !Check_inf ? sm.row_max(mi) : (sm.row_max(mi) == -INFINITY ? 0.0f : sm.row_max(mi));
        sc[mi] = exp2f((scores_max_prev(mi) - cur) * softmax_scale_log2);
        sm.row_sum(mi) *= sc[mi];
        all_one &= (sc[mi] == 1.0f);
    }
    const bool skip = __all_sync(0xffffffffu, all_one);
    if constexpr (kCount) {
        const unsigned lanes = __popc(__ballot_sync(0xffffffffu, all_one));
        cnt[0] += 1; cnt[1] += skip ? 1u : 0u; cnt[2] += lanes;
    }
    if (!skip) {
        #pragma unroll
        for (int mi = 0; mi < size(sm.row_max); ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= sc[mi]; }
        }
    }
    F::scale_apply_exp2(scores, sm.row_max, softmax_scale_log2);
    F::reduce_sum</*zero_init=*/false>(scores, sm.row_sum);
}

template <typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K, int P, typename Params>
inline __device__ void fa2_1rowblock(const Params &params, const int bidb, const int bidh, const int m_block) {
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    extern __shared__ char smem_[];
    __shared__ unsigned s_tim[Kernel_traits::kNWarps * kPhases];
    const int tidx = threadIdx.x;
    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    static_assert(!Kernel_traits::Share_Q_K_smem && !Kernel_traits::Is_Q_in_regs);

    unsigned long long t_start = 0;
    if constexpr (P & TIMER) { if (tidx == 0) { t_start = gtime(); } }
    Rec<P, kNWarps> rec;
    rec.init(s_tim);
    unsigned lzc[3] = {0u, 0u, 0u};   // COUNT: lazy-rescale calls, warp skips, all-one lanes

    const F::BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;
    const int n_block_min = 0;
    int n_block_max = cute::ceil_div(binfo.actual_seqlen_k, kBlockN);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q, kBlockN));
    }
    if (n_block_max <= n_block_min) return;   // probes: callers never pass rows that see no key
    const int n_blocks_cta = n_block_max - n_block_min;

    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q_ptr)
                                          + binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gQ = local_tile(mQ(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));
    Tensor mK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr)
                                          + binfo.k_offset(params.k_batch_stride, params.k_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
                            make_stride(params.k_row_stride, params.k_head_stride, _1{}));
    Tensor gK = local_tile(mK(_, bidh / params.h_h_k_ratio, _), Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));
    Tensor mV = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.v_ptr)
                                          + binfo.k_offset(params.v_batch_stride, params.v_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
                            make_stride(params.v_row_stride, params.v_head_stride, _1{}));
    Tensor gV = local_tile(mV(_, bidh / params.h_h_k_ratio, _), Shape<Int<kBlockN>, Int<kHeadDim>>{}, make_coord(_, 0));

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename Kernel_traits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + size(sQ), typename Kernel_traits::SmemLayoutKV{});
    Tensor sV = make_tensor(sK.data() + size(sK), typename Kernel_traits::SmemLayoutKV{});
    Tensor sVt = make_tensor(sV.data(), typename Kernel_traits::SmemLayoutVtransposed{});
    Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    typename Kernel_traits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
    Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
    Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
    Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
    Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

    typename Kernel_traits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma.partition_fragment_B(sK);
    Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);
    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);
    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
    Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
    Tensor tQcQ = gmem_thr_copy_QKV.partition_S(cQ);
    Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));
    if (!Is_even_K) {
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(0, 0, k)) < params.d; }
        #pragma unroll
        for (int k = 0; k < size(tKVpKV); ++k) { tKVpKV(k) = get<1>(tKVcKV(0, 0, k)) < params.d; }
    }

    F::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV, tQgQ, tQsQ, tQcQ, tQpQ, binfo.actual_seqlen_q - m_block * kBlockM);
    int n_block = n_block_max - 1;
    F::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block), tKsK, tKVcKV, tKVpKV,
                                   binfo.actual_seqlen_k - n_block * kBlockN);
    cute::cp_async_fence();
    clear(acc_o);
    F::Softmax<2 * size<1>(acc_o)> softmax;
    F::Mask<Is_causal, /*Is_local=*/false, /*Has_alibi=*/false> mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q, -1, 0, 0.f);
    const float noexp_scale = params.scale_softmax;

    constexpr int n_masking_steps = !Is_causal ? 1 : (Is_even_MN ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    auto body = [&](auto is_first_c, auto masking_c, auto causal_mask_c) __attribute__((always_inline)) {
        constexpr bool kFirst = decltype(is_first_c)::value;
        constexpr bool kMasking = decltype(masking_c)::value;
        constexpr bool kCausalMask = decltype(causal_mask_c)::value;
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);
        F::cp_async_wait<0>();
        __syncthreads();
        rec.lap(0);
        if (kMasking && kFirst) {
            F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV,
                                                                 tKVcKV, tKVpKV, binfo.actual_seqlen_k - n_block * kBlockN);
        } else if (!(P & NOGMEM)) {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV, tKVcKV, tKVpKV);
        }
        cute::cp_async_fence();
        if constexpr (P & NOQK) {
        } else if constexpr (P & NOLDSM) {
            gemm_once(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q,
                      smem_thr_copy_K);
        } else if constexpr (P & HALFK) {
            gemm_halfb</*A_in_regs=*/false>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
                                            smem_thr_copy_Q, smem_thr_copy_K);
        } else {
            F::gemm</*A_in_regs=*/false>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
                                         smem_thr_copy_Q, smem_thr_copy_K);
        }
        if (kMasking) {
            mask.template apply_mask<kCausalMask, Is_even_MN>(acc_s, n_block * kBlockN,
                                                              m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);
        }
        rec.lap(1);
        F::cp_async_wait<0>();
        __syncthreads();
        rec.lap(2);
        if (n_block > n_block_min && !(P & NOGMEM)) {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsK, tKVcKV, tKVpKV);
            cute::cp_async_fence();
        }
        if (!kMasking) {
            mask.template apply_mask</*Causal_mask=*/false>(acc_s, n_block * kBlockN,
                                                            m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);
        }
        if constexpr (P & NOEXP) {
            #pragma unroll
            for (int i = 0; i < size(acc_s); ++i) { acc_s(i) *= noexp_scale; }
        } else if constexpr ((P & LAZYRS) && !kFirst) {
            lazy_rescale_o</*Check_inf=*/kMasking && Is_causal, (P & COUNT) != 0>(softmax, acc_s, acc_o,
                                                                                    params.scale_softmax_log2, lzc);
        } else {
            softmax.template softmax_rescale_o</*Is_first=*/kFirst, /*Check_inf=*/kMasking && Is_causal>(
                acc_s, acc_o, params.scale_softmax_log2);
        }
        Tensor rP = F::convert_type<Element>(acc_s);
        Tensor tOrP = make_tensor(rP.data(), F::convert_layout_acc_Aregs<typename Kernel_traits::TiledMma>(rP.layout()));
        rec.lap(3);
        if constexpr (P & PSTORE) {
            Tensor sP = make_tensor(sV.data() + size(sV), typename Kernel_traits::SmemLayoutP{});
            auto pw = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma);
            auto pw_thr = pw.get_thread_slice(tidx);
            Tensor tPrP = pw_thr.retile_S(rP);
            Tensor tPsP = pw_thr.partition_D(sP);
            cute::copy(pw, tPrP, tPsP);
            __syncthreads();
            rec.lap(5);
        }
        if constexpr (P & BAR3) { __syncthreads(); rec.lap(6); }
        if constexpr (P & NOPV) {
        } else if constexpr (P & NOLDSM) {
            gemm_rs_once(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        } else if constexpr (P & HALFV) {
            gemm_rs_halfb(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        } else {
            F::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        }
        rec.lap(4);
    };

    #pragma unroll
    for (int masking_step = 0; masking_step < n_masking_steps; ++masking_step, --n_block) {
        if (masking_step == 0) {
            body(std::true_type{}, std::true_type{}, std::integral_constant<bool, Is_causal>{});
        } else {
            body(std::false_type{}, std::true_type{}, std::integral_constant<bool, Is_causal>{});
        }
        if (n_masking_steps > 1 && n_block <= n_block_min) { --n_block; break; }
    }
    for (; n_block >= n_block_min; --n_block) {
        body(std::false_type{}, std::false_type{}, std::false_type{});
    }

    // epilogue (as FA2)
    Tensor lse = softmax.template normalize_softmax_lse</*Is_dropout=*/false>(acc_o, params.scale_softmax, 1.f);
    Tensor rO = F::convert_type<Element>(acc_o);
    Tensor sO = make_tensor(sQ.data(), typename Kernel_traits::SmemLayoutO{});
    auto smem_tiled_copy_O = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor taccOrO = smem_thr_copy_O.retile_S(rO);
    Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
    Tensor mO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.o_ptr)
                                          + binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.o_row_stride, params.o_head_stride, _1{}));
    Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));
    Tensor gLSE = F::get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);
    typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
    auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
    Tensor tOsO = gmem_thr_copy_O.partition_S(sO);
    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
    __syncthreads();
    Tensor tOrO = make_tensor<Element>(shape(tOgO));
    cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
    Tensor taccOcO = thr_mma.partition_C(caccO);
    Tensor taccOcO_row = logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
    if (get<1>(taccOcO_row(0)) == 0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccOcO_row(mi));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM) { gLSE(row) = lse(mi); }
        }
    }
    Tensor cO = make_identity_tensor(make_shape(size<0>(sO), size<1>(sO)));
    Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
    if (!Is_even_K) {
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d; }
    }
    F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM);
    rec.lap(7);

    if constexpr (P & TIMER) {
        __syncthreads();
        long long *out = reinterpret_cast<long long *>(params.p_ptr) + cta_linear() * (kHdr + kNWarps * kPhases);
        if (tidx == 0) {
            out[0] = smid();
            out[1] = (long long)t_start;
            out[2] = (long long)gtime();
            out[3] = n_blocks_cta;
        }
        if (tidx < kNWarps * kPhases) { out[kHdr + tidx] = s_tim[tidx]; }
    }
    if constexpr (P & COUNT) {
        long long *out = reinterpret_cast<long long *>(params.p_ptr) + cta_linear() * (kHdr + kNWarps * kPhases);
        if (tidx == 0) { out[0] = smid(); out[3] = n_blocks_cta; }
        if ((tidx & 31) == 0) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) { out[kHdr + (tidx / 32) * kPhases + c] = lzc[c]; }
        }
    }
}

}  // namespace probe
