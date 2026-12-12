#include "probe_common.h"
using namespace probe;
bool launch_fa2_b(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (causal) {
        switch (p) { PROBE_FA2(true, LAZYRS) PROBE_FA2(true, LAZYRS | COUNT) default: return false; }
    }
    switch (p) {
        PROBE_FA2(false, NOGMEM) PROBE_FA2(false, BAR3) PROBE_FA2(false, NOLDSM)
        PROBE_FA2(false, NOEXP | NOLDSM | NOGMEM) PROBE_FA2(false, NOQK | NOPV) PROBE_FA2(false, NOEXP | NOGMEM) PROBE_FA2(false, LAZYRS) PROBE_FA2(false, LAZYRS | COUNT) PROBE_FA2(false, HALFK) PROBE_FA2(false, HALFV) PROBE_FA2(false, HALFK | HALFV)
        default: return false;
    }
}
