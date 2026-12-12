// Host-only check of the KSQ index math (csrc/hx_attn/ksq_fwd.h) with the same CuTe / FA2 2.7.4 headers; no GPU.
//  1. the explicit half layouts + pointer offsets address exactly FA2's sQ / sK elements (also through the
//     ldmatrix copy partitions, compared with CuTe's own local_tile of the full swizzled tile);
//  2. after the exchange every thread's assembled S fragment holds FA2's (row, key) coordinates, register by register;
//  3. the (row, column) offsets handed to FA2's Mask reproduce every element's coordinates.
#include <cstdio>
#include <vector>
#include "flash.h"
#include "flash_fwd_kernel.h"
#include "kernel_traits.h"
#include "ksq_fwd.h"
using namespace cute;
using KT = Flash_fwd_kernel_traits<256, 128, 64, 8, false, false, cutlass::bfloat16_t>;
using T = ksq::Traits<KT>;
static int fails = 0;
template <typename L> auto rowcol(L acc_layout) {   // FA2 utils.h convert_layout_acc_rowcol (device-only there)
    auto l = logical_divide(acc_layout, Shape<_2>{});
    return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
}
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf(__VA_ARGS__); printf("\n"); } } } while (0)

int main() {
    // 1. smem: encode (row, col) at FA2's address, read back through the KSQ views
    std::vector<cutlass::bfloat16_t> bq(128 * 256), bk(64 * 256);
    Tensor sQ = make_tensor(make_smem_ptr(bq.data()), typename KT::SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(bk.data()), typename KT::SmemLayoutKV{});
    for (int r = 0; r < 128; ++r) for (int c = 0; c < 256; ++c) sQ(r, c) = cutlass::bfloat16_t::bitcast(uint16_t(r * 256 + c));
    for (int r = 0; r < 64; ++r) for (int c = 0; c < 256; ++c) sK(r, c) = cutlass::bfloat16_t::bitcast(uint16_t(r * 256 + c));
    for (int wn = 0; wn < 2; ++wn) {
        Tensor sQo = make_tensor(sQ.data() + wn * T::kQHalf, typename T::SmemLayoutQHalf{});
        Tensor sKh = make_tensor(sK.data() + wn * T::kKHalf, typename T::SmemLayoutKHalf{});
        for (int r = 0; r < 64; ++r) for (int c = 0; c < 256; ++c)
            CHECK(sQo(r, c).raw() == (64 * wn + r) * 256 + c, "Q half wn %d (%d,%d) -> %d", wn, r, c, sQo(r, c).raw());
        for (int r = 0; r < 32; ++r) for (int c = 0; c < 256; ++c)
            CHECK(sKh(r, c).raw() == (32 * wn + r) * 256 + c, "K half wn %d (%d,%d) -> %d", wn, r, c, sKh(r, c).raw());
        // through the ldmatrix copy partitions, against CuTe's local_tile of the full swizzled tile
        typename T::TiledMmaQK mma_qk;
        auto cpQ = make_tiled_copy_A(typename KT::SmemCopyAtom{}, mma_qk);
        auto cpK = make_tiled_copy_B(typename KT::SmemCopyAtom{}, mma_qk);
        Tensor lQ = local_tile(sQ, Shape<_64, Int<256>>{}, make_coord(wn, 0));
        Tensor lK = local_tile(sK, Shape<_32, Int<256>>{}, make_coord(wn, 0));
        for (int tq = 0; tq < 128; ++tq) {
            Tensor a = cpQ.get_thread_slice(tq).partition_S(sQo), b = cpQ.get_thread_slice(tq).partition_S(lQ);
            Tensor x = cpK.get_thread_slice(tq).partition_S(sKh), y = cpK.get_thread_slice(tq).partition_S(lK);
            CHECK(size(a) == size(b) && size(x) == size(y), "partition sizes");
            for (int i = 0; i < size(a); ++i) CHECK(a(i).raw() == b(i).raw(), "Q copy part wn %d tq %d i %d", wn, tq, i);
            for (int i = 0; i < size(x); ++i) CHECK(x(i).raw() == y(i).raw(), "K copy part wn %d tq %d i %d", wn, tq, i);
            if (tq == 0 && wn == 0) printf("copy partitions: Q %d, K %d elements per thread\n", int(size(a)), int(size(x)));
        }
    }
    // 2. fragments: FA2's acc_s coordinates vs KSQ own / received
    typename KT::TiledMma mma;
    typename T::TiledMmaQK mma_qk;
    Tensor cS = make_identity_tensor(Shape<_128, _64>{});
    Tensor cH = make_identity_tensor(Shape<_64, _32>{});
    auto ksq_coord = [&](int tidx, bool own, int i) {
        const int wn = (tidx / 32) >> 2;
        auto c = mma_qk.get_thread_slice(tidx & 127).partition_C(cH)(i);
        const int rb = own ? 64 * wn : 64 * (1 - wn);
        return std::make_pair(int(get<0>(c)) + rb, int(get<1>(c)) + 32 * wn);
    };
    int nchk = 0;
    for (int tidx = 0; tidx < 256; ++tidx) {
        const int wn = (tidx / 32) >> 2, wm = (tidx / 32) & 3, lane = tidx % 32;
        Tensor f = mma.get_thread_slice(tidx).partition_C(cS);   // (4, 1, 8)
        Tensor h = mma_qk.get_thread_slice(tidx & 127).partition_C(cH);
        CHECK(size(f) == 32 && size(h) == 16, "fragment sizes %d %d", int(size(f)), int(size(h)));
        for (int i = 0; i < 16; ++i) {
            auto own = ksq_coord(tidx, true, i), rcv = ksq_coord(tidx ^ 128, false, i);
            auto lo = wn ? rcv : own, hi = wn ? own : rcv;
            CHECK(int(get<0>(f(i))) == lo.first && int(get<1>(f(i))) == lo.second, "t %d i %d FA2 (%d,%d) KSQ lo (%d,%d)",
                  tidx, i, int(get<0>(f(i))), int(get<1>(f(i))), lo.first, lo.second);
            CHECK(int(get<0>(f(16 + i))) == hi.first && int(get<1>(f(16 + i))) == hi.second,
                  "t %d i %d FA2 (%d,%d) KSQ hi (%d,%d)", tidx, 16 + i, int(get<0>(f(16 + i))), int(get<1>(f(16 + i))), hi.first, hi.second);
            nchk += 2;
        }
        // 3. mask offsets: FA2 Mask computes row = row_off + mi * stride + i * 8, col = col_off + (lane % 4) * 2 + nj * 8 + j
        auto hr = make_tensor(h.data(), rowcol(h.layout()));   // ((2, 1), (2, 4))
        for (int own = 0; own < 2; ++own) {
            const int row_off = (own ? 64 * wn : 64 * (1 - wn)) + 16 * wm + lane / 4, col_off = 32 * wn;
            for (int i = 0; i < 2; ++i) for (int nj = 0; nj < 4; ++nj) for (int j = 0; j < 2; ++j) {
                auto c = hr(make_coord(i, 0), make_coord(j, nj));
                const int row = int(get<0>(c)) + (own ? 64 * wn : 64 * (1 - wn)), col = int(get<1>(c)) + 32 * wn;
                CHECK(row == row_off + i * 8 && col == col_off + (lane % 4) * 2 + nj * 8 + j, "mask t %d own %d", tidx, own);
            }
        }
    }
    printf("fragment checks %d, failures %d\n", nchk, fails);
    printf(fails ? "KSQ LAYOUT CHECK FAIL\n" : "KSQ LAYOUT CHECK PASS\n");
    return fails != 0;
}
