// KSQ: FA2 2.7.4's hd256 SM80 forward with key-split QK warp pairs (research; prefill_ceiling_a100.md sections 15-16).
//
// q76 measured the reason: in FA2's QK every warp reads Q 8 KB + K 32 KB per 64-key block for 128 HMMA (320 B per
// HMMA against the A100's 256 B shared-memory budget per HMMA), so QK is shared-memory-bound and halving the K loads
// alone gave -8.6 / -8.8 %. KSQ removes that excess without dropping work:
//   QK: warp w = wm + 4 wn computes S for its own rows 64 wn + 16 wm + [0, 16) AND its partner's rows
//       64 (1 - wn) + 16 wm + [0, 16), over keys [32 wn, 32 wn + 32). Every K fragment feeds two row atoms:
//       Q 16 KB + K 16 KB per warp and block (256 B per HMMA, the balance point), same 128 HMMA.
//   Exchange: the partner's row atom (16 fp32 per lane, 2 KB per warp) goes through shared memory around FA2's
//       existing post-QK barrier (no new barrier). Warp w then holds FA2's S fragment of rows 16 w + [0, 16).
//   Softmax, P conversion, PV, epilogue: FA2's code, unchanged.
// Bit-identical to FA2 by construction: every S element comes from the same HMMA sequence over the same k-steps,
// masking uses FA2's Mask with the element's own row / column, everything after the exchange is FA2's code on the
// same register image. Shared memory: FA2's 128 KB + 16 KB exchange buffer (1 CTA per SM, as FA2).
#pragma once
#include "attn_probe.h"

namespace ksq {
using namespace cute;
namespace F = FLASH_NAMESPACE;

// LAZYRS: exact lazy acc_o rescale (probe::lazy_rescale_o; differs from FA2 only for subnormal accumulators, q76).
// NOXCHG: DIAGNOSTIC ONLY, wrong output: the exchange is removed (cost of the exchange).
enum : int { LAZYRS = 1, NOXCHG = 2 };

template <typename KT>
struct Traits {
    static constexpr int kHeadDim = KT::kHeadDim, kBlockM = KT::kBlockM, kBlockN = KT::kBlockN;
    static_assert(KT::kNWarps == 8 && kBlockM == 128 && kBlockN == 64 && kHeadDim == 256 && KT::kSwizzle == 3);
    using TiledMmaQK = TiledMMA<typename KT::MMA_Atom_Arch, Layout<Shape<_4, _1, _1>>, Tile<_64, _16, _16>>;
    // Row halves of FA2's swizzled tiles (tile_to_shape stacks the 8 x 64 atoms along rows first: row-atom stride 512
    // elements, column-atom stride 512 * rows / 8). A half starts at a multiple of 512 elements, which Swizzle<3,3,3>
    // (bits 3-8) leaves unchanged, so pointer offset + half layout addresses exactly FA2's elements.
    using SmemLayoutQHalf = decltype(composition(
        Swizzle<3, 3, 3>{}, Layout<Shape<Shape<_8, _8>, Shape<_64, _4>>, Stride<Stride<_64, _512>, Stride<_1, Int<512 * 16>>>>{}));
    using SmemLayoutKHalf = decltype(composition(
        Swizzle<3, 3, 3>{}, Layout<Shape<Shape<_8, _4>, Shape<_64, _4>>, Stride<Stride<_64, _512>, Stride<_1, Int<512 * 8>>>>{}));
    static constexpr int kQHalf = 64 / 8 * 512;   // elements: rows [64, 128) of sQ
    static constexpr int kKHalf = 32 / 8 * 512;   // elements: rows [32, 64) of sK
    static constexpr int kXchgBytes = 8 * 4 * 32 * 16;   // 8 warps x 4 float4 x 32 lanes
    static constexpr int kSmemSize = KT::kSmemSize + kXchgBytes;
};

// QK over two row atoms that share every K fragment; k-steps in FA2's order (0..15) for each accumulator.
template <typename Acc, typename RA, typename RB, typename SA, typename SB, typename Mma, typename CA, typename CB,
          typename TA, typename TB>
__forceinline__ __device__ void gemm_pair(Acc &acc_own, Acc &acc_oth, RA &rQo, RA &rQx, RB &rK, SA const &sQo,
                                          SA const &sQx, SB const &sK, Mma mma, CA cpA, CB cpB, TA thrA, TB thrB) {
    Tensor vQo = thrA.retile_D(rQo);
    Tensor vQx = thrA.retile_D(rQx);
    Tensor vK = thrB.retile_D(rK);
    cute::copy(cpA, sQx(_, _, _0{}), vQx(_, _, _0{}));
    cute::copy(cpB, sK(_, _, _0{}), vK(_, _, _0{}));
    cute::copy(cpA, sQo(_, _, _0{}), vQo(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(rQo); ++i) {
        if (i < size<2>(rQo) - 1) {
            cute::copy(cpA, sQx(_, _, i + 1), vQx(_, _, i + 1));
            cute::copy(cpB, sK(_, _, i + 1), vK(_, _, i + 1));
            cute::copy(cpA, sQo(_, _, i + 1), vQo(_, _, i + 1));
        }
        cute::gemm(mma, rQx(_, _, i), rK(_, _, i), acc_oth);   // partner's rows first: final one step earlier
        cute::gemm(mma, rQo(_, _, i), rK(_, _, i), acc_own);
    }
}

template <typename KT, bool Is_causal, bool Is_even_MN, bool Is_even_K, int P, typename Params>
inline __device__ void ksq_1rowblock(const Params &params, const int bidb, const int bidh, const int m_block) {
    using Element = typename KT::Element;
    using T = Traits<KT>;
    extern __shared__ char smem_[];
    const int tidx = threadIdx.x;
    constexpr int kBlockM = KT::kBlockM;
    constexpr int kBlockN = KT::kBlockN;
    constexpr int kHeadDim = KT::kHeadDim;
    static_assert(!KT::Share_Q_K_smem && !KT::Is_Q_in_regs);
    const int warp = tidx / 32, lane = tidx % 32, wm = warp & 3, wn = warp >> 2;
    unsigned lzc[3] = {0u, 0u, 0u};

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
    float4 *xbuf = reinterpret_cast<float4 *>(smem_ + KT::kSmemSize);

    typename KT::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
    Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
    Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
    Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
    Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

    // softmax / PV / epilogue: FA2's tiled MMA (warp w owns rows 16 w + [0, 16))
    typename KT::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);
    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    auto smem_tiled_copy_V = make_tiled_copy_B(typename KT::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    // QK: key-split pairs (warps w and w ^ 4); the 4-warp QK MMA is indexed by the thread's place in its half
    typename T::TiledMmaQK mma_qk;
    const int tq = tidx & 127;
    auto thr_qk = mma_qk.get_thread_slice(tq);
    Tensor sQo = make_tensor(sQ.data() + wn * T::kQHalf, typename T::SmemLayoutQHalf{});
    Tensor sQx = make_tensor(sQ.data() + (1 - wn) * T::kQHalf, typename T::SmemLayoutQHalf{});
    Tensor sKh = make_tensor(sK.data() + wn * T::kKHalf, typename T::SmemLayoutKHalf{});
    Tensor tSrQo = thr_qk.partition_fragment_A(sQo);
    Tensor tSrQx = thr_qk.partition_fragment_A(sQx);
    Tensor tSrK = thr_qk.partition_fragment_B(sKh);
    auto cpQ = make_tiled_copy_A(typename KT::SmemCopyAtom{}, mma_qk);
    auto thr_cpQ = cpQ.get_thread_slice(tq);
    Tensor tSsQo = thr_cpQ.partition_S(sQo);
    Tensor tSsQx = thr_cpQ.partition_S(sQx);
    auto cpK = make_tiled_copy_B(typename KT::SmemCopyAtom{}, mma_qk);
    auto thr_cpK = cpK.get_thread_slice(tq);
    Tensor tSsK = thr_cpK.partition_S(sKh);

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

    // element coordinates of this thread's QK fragments (rows of the tile, keys of the block)
    const int row_own = m_block * kBlockM + 64 * wn + 16 * wm + lane / 4;
    const int row_oth = m_block * kBlockM + 64 * (1 - wn) + 16 * wm + lane / 4;

    constexpr int n_masking_steps = !Is_causal ? 1 : (Is_even_MN ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    auto body = [&](auto is_first_c, auto masking_c, auto causal_mask_c) __attribute__((always_inline)) {
        constexpr bool kFirst = decltype(is_first_c)::value;
        constexpr bool kMasking = decltype(masking_c)::value;
        constexpr bool kCausalMask = decltype(causal_mask_c)::value;
        Tensor acc_own = partition_fragment_C(mma_qk, Shape<_64, _32>{});   // (4, 1, 4)
        Tensor acc_oth = partition_fragment_C(mma_qk, Shape<_64, _32>{});
        clear(acc_own);
        clear(acc_oth);
        F::cp_async_wait<0>();
        __syncthreads();
        if (kMasking && kFirst) {
            F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV,
                                                                 tKVcKV, tKVpKV, binfo.actual_seqlen_k - n_block * kBlockN);
        } else {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV, tKVcKV, tKVpKV);
        }
        cute::cp_async_fence();
        gemm_pair(acc_own, acc_oth, tSrQo, tSrQx, tSrK, tSsQo, tSsQx, tSsK, mma_qk, cpQ, cpK, thr_cpQ, thr_cpK);
        const int col0 = n_block * kBlockN + 32 * wn;
        if (kMasking) {
            mask.template apply_mask<kCausalMask, Is_even_MN>(acc_oth, col0, row_oth, 64);
            mask.template apply_mask<kCausalMask, Is_even_MN>(acc_own, col0, row_own, 64);
        }
        if constexpr (!(P & NOXCHG)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xbuf[(warp * 4 + j) * 32 + lane] = make_float4(acc_oth(4 * j), acc_oth(4 * j + 1), acc_oth(4 * j + 2), acc_oth(4 * j + 3));
            }
        }
        F::cp_async_wait<0>();
        __syncthreads();
        if (n_block > n_block_min) {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsK, tKVcKV, tKVpKV);
            cute::cp_async_fence();
        }
        // (FA2's apply_mask</*Causal_mask=*/false> on non-masking blocks is a no-op without alibi: not repeated)
        Tensor acc_rcv = make_fragment_like(acc_own);
        if constexpr (!(P & NOXCHG)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 t = xbuf[((warp ^ 4) * 4 + j) * 32 + lane];
                acc_rcv(4 * j) = t.x; acc_rcv(4 * j + 1) = t.y; acc_rcv(4 * j + 2) = t.z; acc_rcv(4 * j + 3) = t.w;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < size(acc_rcv); ++i) { acc_rcv(i) = acc_oth(i); }
        }
        // FA2's S fragment of rows 16 w + [0, 16): n-atoms 0-3 = keys [0, 32), 4-7 = keys [32, 64)
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});   // (4, 1, 8)
        static_assert(decltype(size(acc_s))::value == 2 * decltype(size(acc_own))::value);
        constexpr int kH = decltype(size(acc_own))::value;
        #pragma unroll
        for (int i = 0; i < kH; ++i) {
            acc_s(i) = wn ? acc_rcv(i) : acc_own(i);
            acc_s(kH + i) = wn ? acc_own(i) : acc_rcv(i);
        }
        if constexpr ((P & LAZYRS) && !kFirst) {
            probe::lazy_rescale_o</*Check_inf=*/kMasking && Is_causal, false>(softmax, acc_s, acc_o,
                                                                               params.scale_softmax_log2, lzc);
        } else {
            softmax.template softmax_rescale_o</*Is_first=*/kFirst, /*Check_inf=*/kMasking && Is_causal>(
                acc_s, acc_o, params.scale_softmax_log2);
        }
        Tensor rP = F::convert_type<Element>(acc_s);
        Tensor tOrP = make_tensor(rP.data(), F::convert_layout_acc_Aregs<typename KT::TiledMma>(rP.layout()));
        F::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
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

    // epilogue (FA2's)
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
    if (!Is_even_K) {
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d; }
    }
    F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM);
    (void)lzc;
}

}  // namespace ksq
