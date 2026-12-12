#include "probe_common.h"
using namespace probe;
bool launch_fa2_a(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (causal) {
        switch (p) { PROBE_FA2(true, 0) PROBE_FA2(true, TIMER) default: return false; }
    }
    switch (p) {
        PROBE_FA2(false, 0) PROBE_FA2(false, TIMER) PROBE_FA2(false, NOEXP) PROBE_FA2(false, NOQK)
        PROBE_FA2(false, NOPV) PROBE_FA2(false, TIMER | BAR3)
        default: return false;
    }
}
