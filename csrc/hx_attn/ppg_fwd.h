// PPG: FA2 2.7.4's hd256 SM80 forward with two ping-pong warp groups (research; prefill_ceiling_a100.md section 17).
//
// q73-q77 measured why FA2 hd256 runs at ~5,950 cycles per 64-key block when the tensor pipe needs 4,096 and shared
// memory 5,000: FA2's two CTA-wide barriers keep all 8 warps in the same phase, so during the softmax phase (~900
// cycles) neither the tensor pipe nor shared memory has work. PPG keeps every warp's arithmetic identical to FA2 (each
// warp: its 16 rows, QK -> softmax -> PV per 64-key block, same instruction order) and only changes who waits for whom:
//   G0 = warps 0-3 (rows 0-63), G1 = warps 4-7 (rows 64-127); G1 issues all in-loop K/V copies (128-thread copy).
//   Named barriers replace __syncthreads in the loop (turn order on the tensor pipe per block n):
//       G0 QK(n) -> G1 QK(n) -> G0 PV(n) -> G1 PV(n) -> G0 QK(n-1) ...
//   so G0's softmax runs under G1's QK and G1's softmax under G0's PV.
//   KREADY  G1 arrives after K(n) landed (its wait + group barrier), G0 syncs before QK(n)   (not for the first block)
//   KFREE   G0 arrives after QK(n), G1 syncs before QK(n) (turn) and before overwriting K with K(n-1)
//   BPV     G1 arrives after QK(n) and V(n) landed, G0 syncs before PV(n) (turn + data)
//   VFREE   G0 arrives after PV(n), G1 syncs before PV(n) (turn) and before overwriting V with V(n-1)
// Single K and V buffers as FA2 (128 KB, 1 CTA per SM): K(n-1) loads under G0 PV(n) + G1 PV(n), V(n-1) under the two
// QK phases of the next block. Bit-identical to FA2 by construction (per-warp math unchanged).
// kTurn = false (probe "ppg_free"): data dependencies only, no turn order (exact; tests whether the order matters).
#pragma once
#include "attn_probe.h"

namespace ppg {
using namespace cute;
namespace F = FLASH_NAMESPACE;

enum : int { KREADY = 1, KFREE = 2, BPV = 3, VFREE = 4, G1INT = 5 };
__device__ __forceinline__ void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }

template <typename KT, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool kTurn, typename Params>
inline __device__ void ppg_1rowblock(const Params &params, const int bidb, const int bidh, const int m_block) {
    using Element = typename KT::Element;
    extern __shared__ char smem_[];
    const int tidx = threadIdx.x;
    constexpr int kBlockM = KT::kBlockM;
    constexpr int kBlockN = KT::kBlockN;
    constexpr int kHeadDim = KT::kHeadDim;
    constexpr int kNWarps = KT::kNWarps;
    static_assert(kNWarps == 8 && !KT::Share_Q_K_smem && !KT::Is_Q_in_regs);
    const bool g1 = tidx >= 128;

    const F::BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;
    const int n_block_min = 0;
    int n_block_max = cute::ceil_div(binfo.actual_seqlen_k, kBlockN);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q, kBlockN));
    }
    if (n_block_max <= n_block_min) return;   // research kernel: callers never pass rows that see no key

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

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)), typename KT::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + size(sQ), typename KT::SmemLayoutKV{});
    Tensor sV = make_tensor(sK.data() + size(sK), typename KT::SmemLayoutKV{});
    Tensor sVt = make_tensor(sV.data(), typename KT::SmemLayoutVtransposed{});
    Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename KT::SmemLayoutVtransposedNoSwizzle{});

    // all 256 threads: Q, K and V of the first block (FA2's copy); G1 alone: the in-loop K / V copies
    typename KT::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
    Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
    Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
    Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
    Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);
    using GmemCopy128 = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, Element>{},
                                                 Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{}));
    GmemCopy128 g1_copy;
    auto g1_thr_copy = g1_copy.get_thread_slice(tidx & 127);
    Tensor gKg1 = g1_thr_copy.partition_S(gK);
    Tensor sKg1 = g1_thr_copy.partition_D(sK);
    Tensor gVg1 = g1_thr_copy.partition_S(gV);
    Tensor sVg1 = g1_thr_copy.partition_D(sV);
    static_assert(Is_even_K, "PPG: head dim 256 only (no K predicates on the G1 copies)");

    typename KT::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma.partition_fragment_B(sK);
    Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);
    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    auto smem_tiled_copy_Q = make_tiled_copy_A(typename KT::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
    auto smem_tiled_copy_K = make_tiled_copy_B(typename KT::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);
    auto smem_tiled_copy_V = make_tiled_copy_B(typename KT::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
    Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));
    Tensor tQcQ = gmem_thr_copy_QKV.partition_S(cQ);
    Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));
    Tensor cKVg1 = g1_thr_copy.partition_S(cKV);
    Tensor pKVg1 = make_tensor<bool>(make_shape(size<2>(sKg1)));

    // prologue: Q, K(first), V(first) by all threads (FA2's first-block copies, OOB rows cleared for V), one CTA barrier
    F::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV, tQgQ, tQsQ, tQcQ, tQpQ, binfo.actual_seqlen_q - m_block * kBlockM);
    int n_block = n_block_max - 1;
    F::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block), tKsK, tKVcKV, tKVpKV,
                                   binfo.actual_seqlen_k - n_block * kBlockN);
    F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV, tKVcKV, tKVpKV,
                                                         binfo.actual_seqlen_k - n_block * kBlockN);
    cute::cp_async_fence();
    clear(acc_o);
    F::Softmax<2 * size<1>(acc_o)> softmax;
    F::Mask<Is_causal, /*Is_local=*/false, /*Has_alibi=*/false> mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q, -1, 0, 0.f);
    F::cp_async_wait<0>();
    __syncthreads();

    constexpr int n_masking_steps = !Is_causal ? 1 : (Is_even_MN ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    auto body = [&](auto is_first_c, auto masking_c, auto causal_mask_c) __attribute__((always_inline)) {
        constexpr bool kFirst = decltype(is_first_c)::value;
        constexpr bool kMasking = decltype(masking_c)::value;
        constexpr bool kCausalMask = decltype(causal_mask_c)::value;
        const bool has_next = n_block > n_block_min;
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);
        if (!g1) {
            if (!kFirst) { nb_sync(KREADY, 256); }
        } else {
            if constexpr (!kTurn) {
                if (!kFirst) { F::cp_async_wait<0>(); nb_sync(G1INT, 128); }   // V(n)
                nb_arrive(BPV, 256);
            } else {
                nb_sync(KFREE, 256);   // turn: G0's QK(n) first
            }
        }
        F::gemm</*A_in_regs=*/false>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
                                     smem_thr_copy_Q, smem_thr_copy_K);
        if (kMasking) {
            mask.template apply_mask<kCausalMask, Is_even_MN>(acc_s, n_block * kBlockN,
                                                              m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);
        }
        if (!g1) {
            nb_arrive(KFREE, 256);
        } else {
            if constexpr (!kTurn) { nb_sync(KFREE, 256); }   // G0 done reading K(n) before K(n-1) overwrites it
            if (has_next) {
                cute::copy(g1_copy, gKg1(_, _, _, n_block - 1), sKg1);
                cute::cp_async_fence();
            }
            if constexpr (kTurn) {
                if (!kFirst) {   // V(n) (issued after PV(n+1)); K(n-1) may stay in flight
                    if (has_next) { F::cp_async_wait<1>(); } else { F::cp_async_wait<0>(); }
                    nb_sync(G1INT, 128);
                }
                nb_arrive(BPV, 256);
            }
        }
        softmax.template softmax_rescale_o</*Is_first=*/kFirst, /*Check_inf=*/kMasking && Is_causal>(
            acc_s, acc_o, params.scale_softmax_log2);
        Tensor rP = F::convert_type<Element>(acc_s);
        Tensor tOrP = make_tensor(rP.data(), F::convert_layout_acc_Aregs<typename KT::TiledMma>(rP.layout()));
        if (!g1) { nb_sync(BPV, 256); } else { nb_sync(VFREE, 256); }
        F::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
        if (!g1) {
            nb_arrive(VFREE, 256);
        } else if (has_next) {
            cute::copy(g1_copy, gVg1(_, _, _, n_block - 1), sVg1);
            cute::cp_async_fence();
            F::cp_async_wait<1>();   // K(n-1); V(n-1) stays in flight
            nb_sync(G1INT, 128);
            nb_arrive(KREADY, 256);
        }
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
    (void)pKVg1; (void)cKVg1;

    // epilogue (FA2's; sO aliases sQ and each warp writes only its own rows, which only it reads in QK)
    Tensor lse = softmax.template normalize_softmax_lse</*Is_dropout=*/false>(acc_o, params.scale_softmax, 1.f);
    Tensor rO = F::convert_type<Element>(acc_o);
    Tensor sO = make_tensor(sQ.data(), typename KT::SmemLayoutO{});
    auto smem_tiled_copy_O = make_tiled_copy_C(typename KT::SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
    Tensor taccOrO = smem_thr_copy_O.retile_S(rO);
    Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
    Tensor mO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.o_ptr)
                                          + binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.o_row_stride, params.o_head_stride, _1{}));
    Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));
    Tensor gLSE = F::get_lse_tile<typename KT::ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);
    typename KT::GmemTiledCopyO gmem_tiled_copy_O;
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
    F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM);
}

}  // namespace ppg
