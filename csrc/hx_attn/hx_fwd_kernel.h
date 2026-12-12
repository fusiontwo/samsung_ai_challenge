/******************************************************************************
 * HX-PV2: FlashAttention-2 forward for head dim 256 on SM80 with the PV product split over (M, D) warps.
 *
 * Derived from FlashAttention-2 v2.7.4 (Tri Dao, BSD-3-Clause, csrc/flash_attn/src/flash_fwd_kernel.h).
 *
 * Why: FA2's hd256 A100 kernel (128 x 64 tile, 8 warps stacked along M, 254 registers, 1 CTA / SM) makes every warp
 * read the whole K and V tile from shared memory: per KV block 5,120 smem cycles (Q 64 KB + K 256 KB + V 256 KB reads,
 * 64 KB cp.async writes at 128 B / clock) against 4,096 tensor-core cycles, i.e. shared-memory bound at <= 80 % of the
 * tensor peak before softmax and barriers.
 * What changes: QK^T, the mask and the online softmax run exactly as in FA2 (8 warps x 16 rows). The probabilities P
 * (bf16, the same values FA2 feeds its PV mma) and the per-row rescale factors go to shared memory; PV runs on a
 * 4 (M) x 2 (D) warp grid (each warp 32 rows x 128 head-dim columns), so V is read four times per block instead of
 * eight (P is written once and read twice): 4,480 smem cycles per block (ceiling 91 %). Each output element sees the same mma.sync k-steps in the same
 * order, the same rescale multiply and the same normalisation as in FA2, so the result is meant to be bit-identical
 * (tests/correctness/test_hx_attn.py checks it against vLLM's FA2).
 * Scope: bf16, head dim 256, no dropout / alibi / local window / softcap / returned softmax; varlen or batched.
 ******************************************************************************/
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>

#include "namespace_config.h"
#include "block_info.h"
#include "kernel_traits.h"
#include "utils.h"
#include "softmax.h"
#include "mask.h"
#include "attn_probe.h"   // probe bits (Probe = 0 in serving: no timer, no change)

namespace hx {

using namespace cute;
namespace F = FLASH_NAMESPACE;

template <int kHeadDim_, int kBlockM_, int kBlockN_, int kNWarps_, int kWarpsM_PV_, typename elem_type = cutlass::bfloat16_t>
struct Hx_fwd_traits : public ::Flash_fwd_kernel_traits<kHeadDim_, kBlockM_, kBlockN_, kNWarps_, false, false, elem_type> {
    using Base = ::Flash_fwd_kernel_traits<kHeadDim_, kBlockM_, kBlockN_, kNWarps_, false, false, elem_type>;
    using Element = typename Base::Element;
    static constexpr int kWarpsM_PV = kWarpsM_PV_;
    static constexpr int kWarpsN_PV = kNWarps_ / kWarpsM_PV_;
    static_assert(kWarpsM_PV * kWarpsN_PV == kNWarps_);
    static_assert(kBlockM_ % (16 * kWarpsM_PV) == 0 && kHeadDim_ % (16 * kWarpsN_PV) == 0);
    // PV: warps (kWarpsM_PV x kWarpsN_PV) over (M, D); each warp takes 16 contiguous D columns per tile step (as FA2's
    // single-warp-N tile), so B (V^T) fragments load with the same ldmatrix.x4.trans as in FA2.
    using TiledMmaPV = TiledMMA<
        typename Base::MMA_Atom_Arch,
        Layout<Shape<Int<kWarpsM_PV>, Int<kWarpsN_PV>, _1>>,
        Tile<Int<16 * kWarpsM_PV>, Layout<Shape<_8, Int<kWarpsN_PV>, _2>, Stride<_1, _16, _8>>, _16>>;
    static constexpr int kBlockNSmem = kBlockN_ % 64 == 0 ? 64 : 32;
    static constexpr int kSwizzleP = kBlockNSmem == 32 ? 2 : 3;
    using SmemLayoutAtomP = decltype(composition(Swizzle<kSwizzleP, 3, 3>{},
                                                 Layout<Shape<_8, Int<kBlockNSmem>>, Stride<Int<kBlockNSmem>, _1>>{}));
    using SmemLayoutP = decltype(tile_to_shape(SmemLayoutAtomP{}, Shape<Int<kBlockM_>, Int<kBlockN_>>{}));
    static constexpr int kSmemPSize = kBlockM_ * kBlockN_ * int(sizeof(Element));
    static constexpr int kSmemRowSize = kBlockM_ * int(sizeof(float));
    static constexpr int kSmemSize = Base::kSmemSize + kSmemPSize + kSmemRowSize;
};

// FA2's online softmax with the acc_o rescale factored out: returns the factor per row instead of applying it.
template <int kNRows>
struct SoftmaxRows {
    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max, row_sum;

    template <bool Is_first, bool Check_inf, typename Tensor0>
    __forceinline__ __device__ void step(Tensor0 &acc_s, float softmax_scale_log2, float (&scale)[kNRows]) {
        Tensor scores = make_tensor(acc_s.data(), F::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(decltype(size<0>(scores))::value == kNRows);
        if (Is_first) {
            F::template reduce_max</*zero_init=*/true>(scores, row_max);
            F::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            F::reduce_sum</*zero_init=*/true>(scores, row_sum);
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { scale[mi] = 1.f; }
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            F::template reduce_max</*zero_init=*/false>(scores, row_max);
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float scores_max_cur = !Check_inf ? row_max(mi) : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                float scores_scale = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                row_sum(mi) *= scores_scale;
                scale[mi] = scores_scale;
            }
            F::scale_apply_exp2(scores, row_max, softmax_scale_log2);
            F::reduce_sum</*zero_init=*/false>(scores, row_sum);
        }
    }

    // FA2 normalize_softmax_lse without touching acc_o: per-row output scale and LSE.
    __forceinline__ __device__ void finish(float softmax_scale, float (&oscale)[kNRows], TensorT &lse) {
        F::SumOp<float> sum_op;
        F::quad_allreduce_(row_sum, row_sum, sum_op);
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse(mi) = (sum == 0.f || sum != sum) ? INFINITY : row_max(mi) * softmax_scale + __logf(sum);
            oscale[mi] = inv_sum;
        }
    }
};

template <typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K, int Probe = 0, typename Params>
inline __device__ void compute_attn_1rowblock_pv2(const Params &params, const int bidb, const int bidh, const int m_block) {
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;
    extern __shared__ char smem_[];
    const int tidx = threadIdx.x;
    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kNWarps = Kernel_traits::kNWarps;

    unsigned long long t_start = 0;
    probe::Rec<Probe, kNWarps> rec;
    if constexpr (Probe & probe::TIMER) {
        __shared__ unsigned s_tim[kNWarps * probe::kPhases];
        if (tidx == 0) { t_start = probe::gtime(); }
        rec.init(s_tim);
    }

    const F::BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    const int n_block_min = 0;
    int n_block_max = cute::ceil_div(binfo.actual_seqlen_k, kBlockN);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q, kBlockN));
    }
    if ((Is_causal || !Is_even_MN) && n_block_max <= n_block_min) {
        // as FA2: write 0 to O and +inf to LSE (only when the query row sees no key)
        Tensor mO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.o_ptr)
                                              + binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)),
                                make_shape(binfo.actual_seqlen_q, params.h, params.d),
                                make_stride(params.o_row_stride, params.o_head_stride, _1{}));
        Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{}, make_coord(m_block, 0));
        Tensor gLSE = F::get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>(params, bidb, bidh, m_block, binfo);
        typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
        Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
        Tensor tOrO = make_tensor<Element>(shape(tOgO));
        clear(tOrO);
        Tensor cO = make_identity_tensor(make_shape(size<0>(gO), size<1>(gO)));
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
        if (!Is_even_K) {
            #pragma unroll
            for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d; }
        }
        F::copy<Is_even_MN, Is_even_K, false, false>(gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO,
                                                     binfo.actual_seqlen_q - m_block * kBlockM);
        #pragma unroll
        for (int m = 0; m < size<1>(tOgO); ++m) {
            const int row = get<0>(tOcO(0, m, 0));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM && get<1>(tOcO(0, m, 0)) == 0) { gLSE(row) = INFINITY; }
        }
        return;
    }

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
    Tensor sP = make_tensor(sV.data() + size(sV), typename Kernel_traits::SmemLayoutP{});
    float *sRow = reinterpret_cast<float *>(smem_ + Kernel_traits::Base::kSmemSize + Kernel_traits::kSmemPSize);

    typename Kernel_traits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
    auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
    Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
    Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
    Tensor tKsK = gmem_thr_copy_QKV.partition_D(sK);
    Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);
    Tensor tVsV = gmem_thr_copy_QKV.partition_D(sV);

    // QK^T + softmax: FA2's tiled MMA (warps along M)
    typename Kernel_traits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma.partition_fragment_B(sK);
    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);
    // P (registers, QK layout) -> sP
    auto smem_tiled_copy_Pw = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma);
    auto smem_thr_copy_Pw = smem_tiled_copy_Pw.get_thread_slice(tidx);
    Tensor tPsP = smem_thr_copy_Pw.partition_D(sP);

    // PV: warps over (M, D)
    typename Kernel_traits::TiledMmaPV tiled_mma_pv;
    auto thr_mma_pv = tiled_mma_pv.get_thread_slice(tidx);
    Tensor tOrP = thr_mma_pv.partition_fragment_A(sP);
    Tensor tOrVt = thr_mma_pv.partition_fragment_B(sVtNoSwizzle);
    auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma_pv);
    auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
    Tensor tOsP = smem_thr_copy_P.partition_S(sP);
    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma_pv);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    Tensor acc_o = partition_fragment_C(tiled_mma_pv, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    Tensor acc_o_rowcol = make_tensor(acc_o.data(), F::convert_layout_acc_rowcol(acc_o.layout()));
    constexpr int kORows = decltype(size<0>(acc_o_rowcol))::value;
    int orow[kORows];
    {
        Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
        Tensor tcO = thr_mma_pv.partition_C(cO);
        Tensor tcO_rowcol = make_tensor(tcO.data(), F::convert_layout_acc_rowcol(tcO.layout()));
        #pragma unroll
        for (int mi = 0; mi < kORows; ++mi) { orow[mi] = get<0>(tcO_rowcol(mi, 0)); }
    }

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
    constexpr int kSRows = 2 * size<1>(partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{}));
    SoftmaxRows<kSRows> softmax;
    float rscale[kSRows];
    const int warp_row0 = (tidx / 32) * 16 + (tidx % 32) / 4;   // this thread's first S row inside the block (QK layout)
    F::Mask<Is_causal, /*Is_local=*/false, /*Has_alibi=*/false> mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q, -1, 0, 0.f);

    // rows of S owned by this thread in the QK layout: warp_row0 + 8 * mi (+ kNWarps * 16 * j for larger tiles);
    // FA2 mask uses the same expression.
    auto write_rows = [&](const float (&v)[kSRows]) {
        if ((tidx % 4) == 0) {
            #pragma unroll
            for (int mi = 0; mi < kSRows; ++mi) { sRow[warp_row0 + (mi % 2) * 8 + (mi / 2) * kNWarps * 16] = v[mi]; }
        }
    };

    constexpr int n_masking_steps = !Is_causal ? 1 : (Is_even_MN ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);

    // always inline: an outlined instance passes acc_o / acc_s through local memory (seen on sm_80, causal)
    auto body = [&](auto is_first_c, auto masking_c, auto causal_mask_c) __attribute__((always_inline)) {
        constexpr bool kFirst = decltype(is_first_c)::value;
        constexpr bool kMasking = decltype(masking_c)::value;
        constexpr bool kCausalMask = decltype(causal_mask_c)::value;
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);
        F::cp_async_wait<0>();
        __syncthreads();   // K(n) landed; every warp is past PV(n+1): sV, sP, sRow are free
        rec.lap(0);
        if (kMasking && kFirst) {
            F::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV,
                                                                 tKVcKV, tKVpKV, binfo.actual_seqlen_k - n_block * kBlockN);
        } else {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tVsV, tKVcKV, tKVpKV);
        }
        cute::cp_async_fence();
        F::gemm</*A_in_regs=*/false>(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
                                     smem_thr_copy_Q, smem_thr_copy_K);
        if (kMasking) {
            mask.template apply_mask<kCausalMask, Is_even_MN>(acc_s, n_block * kBlockN, m_block * kBlockM + warp_row0,
                                                              kNWarps * 16);
        }
        rec.lap(1);
        F::cp_async_wait<0>();
        __syncthreads();   // V(n) landed; every warp is past QK(n): sK is free
        rec.lap(2);
        if (n_block > n_block_min) {
            F::copy</*Is_even_MN=*/true, Is_even_K>(gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsK, tKVcKV, tKVpKV);
            cute::cp_async_fence();
        }
        if (!kMasking) {
            mask.template apply_mask</*Causal_mask=*/false>(acc_s, n_block * kBlockN, m_block * kBlockM + warp_row0,
                                                            kNWarps * 16);
        }
        // FA2: Check_inf = Is_causal in the masking steps, Is_local (false) afterwards
        softmax.template step<kFirst, /*Check_inf=*/kMasking && Is_causal>(acc_s, params.scale_softmax_log2, rscale);
        Tensor rP = F::convert_type<Element>(acc_s);
        rec.lap(3);
        Tensor tPrP = smem_thr_copy_Pw.retile_S(rP);
        cute::copy(smem_tiled_copy_Pw, tPrP, tPsP);
        if (!kFirst) { write_rows(rscale); }
        rec.lap(5);
        if constexpr (!(Probe & probe::NOBAR3)) {
            __syncthreads();   // sP and the rescale factors are visible to the PV warps
        }
        rec.lap(6);
        if (!kFirst && !(Probe & probe::NORESCALE)) {
            #pragma unroll
            for (int mi = 0; mi < kORows; ++mi) {
                const float s = sRow[orow[mi]];
                #pragma unroll
                for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= s; }
            }
        }
        F::gemm</*A_in_regs=*/false>(acc_o, tOrP, tOrVt, tOsP, tOsVt, tiled_mma_pv, smem_tiled_copy_P, smem_tiled_copy_V,
                                     smem_thr_copy_P, smem_thr_copy_V);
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

    // epilogue: normalisation factors and LSE from the softmax owners, applied by the PV owners
    typename SoftmaxRows<kSRows>::TensorT lse = make_fragment_like(softmax.row_sum);
    float oscale[kSRows];
    softmax.finish(params.scale_softmax, oscale, lse);
    __syncthreads();   // every warp is past the last PV: sRow free
    write_rows(oscale);
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < kORows; ++mi) {
        const float s = sRow[orow[mi]];
        #pragma unroll
        for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) { acc_o_rowcol(mi, ni) *= s; }
    }

    Tensor rO = F::convert_type<Element>(acc_o);
    Tensor sO = make_tensor(sQ.data(), typename Kernel_traits::SmemLayoutO{});
    auto smem_tiled_copy_O = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma_pv);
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

    // LSE: written by the softmax owners with FA2's QK-layout row map
    Tensor caccS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
    Tensor taccScS = thr_mma.partition_C(caccS);
    static_assert(decltype(size<0>(taccScS))::value == 4);
    Tensor taccScS_row = logical_divide(taccScS, Shape<_2>{})(make_coord(0, _), _, 0);
    CUTE_STATIC_ASSERT_V(size(lse) == size(taccScS_row));
    if (get<1>(taccScS_row(0)) == 0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccScS_row(mi));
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
    if constexpr (Probe & probe::TIMER) {
        __syncthreads();
        long long *out = reinterpret_cast<long long *>(params.p_ptr)
                         + probe::cta_linear() * (probe::kHdr + kNWarps * probe::kPhases);
        if (tidx == 0) {
            out[0] = probe::smid();
            out[1] = (long long)t_start;
            out[2] = (long long)probe::gtime();
            out[3] = n_block_max - n_block_min;
        }
        if (tidx < kNWarps * probe::kPhases) { out[probe::kHdr + tidx] = rec.base[tidx]; }
    }
}

template <typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K, int Probe = 0>
__global__ void __launch_bounds__(Kernel_traits::kNWarps * 32, 1) hx_fwd_kernel(F::Flash_fwd_params params) {
    const int m_block = blockIdx.x;
    const int bidb = blockIdx.y;
    const int bidh = blockIdx.z;
    compute_attn_1rowblock_pv2<Kernel_traits, Is_causal, Is_even_MN, Is_even_K, Probe>(params, bidb, bidh, m_block);
}

}  // namespace hx
