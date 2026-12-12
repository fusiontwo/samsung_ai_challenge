#include "probe_common.h"
using namespace probe;
// fa2p: FA2 probe body on the HX traits (room for sP); fa2s2 / fa2s1: stock FA2 64 x 64 x 4 (2 / 1 CTAs per SM)
bool launch_fa2_c(const std::string &kind, int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (kind == "fa2p" && !causal && p == PSTORE) {
        probe_launch<PKT>(&fa2_probe_kernel<PKT, false, PSTORE>, PKT::kSmemSize, params, stream);
        return true;
    }
    if (p != 0) { return false; }
    if (kind == "fa2s2") {
        if (causal) { probe_launch<PKT64Q2>(&fa2_stock_kernel<PKT64Q2, true, 2>, PKT64Q2::kSmemSize, params, stream); }
        else { probe_launch<PKT64Q2>(&fa2_stock_kernel<PKT64Q2, false, 2>, PKT64Q2::kSmemSize, params, stream); }
        return true;
    }
    if (kind == "fa2s1") {
        if (causal) { probe_launch<PKT64>(&fa2_stock_kernel<PKT64, true, 1>, PKT64::kSmemSize, params, stream); }
        else { probe_launch<PKT64>(&fa2_stock_kernel<PKT64, false, 1>, PKT64::kSmemSize, params, stream); }
        return true;
    }
    return false;
}
