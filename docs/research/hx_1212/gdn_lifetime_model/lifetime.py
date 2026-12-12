"""Static allocation-lifetime model (MODEL, not measured) of one 8192-token prefill step, Qwen3.5-9B, vLLM 0.34 eager NVIDIA path, Triton/FLA GDN (SM80)."""
import itertools, sys
T = 8192; NT = 128; NSEQ = 1
def bf(w): return T * w * 2 / 2**20          # [T, w] bf16 in MiB
def f32(w): return T * w * 4 / 2**20
ST = NSEQ * 32 * 128 * 128 * 4 / 2**20       # one fp32 GDN state set [N,32,128,128]
H_BUF = NT * 32 * 128 * 128 * 2 / 2**20       # h [1,NT,32,128,128] bf16
SCR = 0.29 * 1024                             # SEG-FA2 per-call scratch (user figure, rc11)

def gdn(flags, spec):
    C1, C2, C3, C4, C5, C6, C7 = (f in flags for f in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"))
    live = {}; trace = []
    def snap(tag): trace.append((tag, sum(live.values()), dict(live)))
    live["x(layer in)"] = bf(4096)
    live["mixed_qkvz"] = bf(12288); snap("in_proj_qkvz")
    live["ba"] = bf(64); snap("in_proj_ba")
    if C3: del live["x(layer in)"]
    if not C7: live["core_attn_out"] = bf(4096); snap("core_attn_out")
    if spec:
        live["E qkv index_select"] = bf(8192); snap("index_select non-spec")
    if C6:
        live["z copy"] = bf(4096)
        if spec: del live["mixed_qkvz"]
        snap("z copy-out")
    live["F conv out"] = bf(8192); snap("causal_conv1d_fn")
    if C6 and not spec: del live["mixed_qkvz"]
    if C1 and spec: del live["E qkv index_select"]
    if spec: live["a/b non-spec copies"] = 2 * bf(32)
    live["q"] = bf(2048); live["k"] = bf(2048); live["v"] = bf(4096); live["g,beta fp32"] = 2 * f32(32)
    snap("fused_post_conv_prep")
    if C2: del live["F conv out"]
    live["initial_state"] = ST; snap("gather_initial_states")
    live["g_cumsum"] = f32(32); snap("fla cumsum")
    live["A kkt fp32"] = f32(32 * 64); snap("fla kkt")
    live["Ai bf16"] = bf(32 * 64); snap("fla solve_tril")
    del live["A kkt fp32"]
    live["w"] = bf(32 * 128)
    if not C5: live["u"] = bf(32 * 128)
    snap("fla recompute_w_u")
    if C4: del live["Ai bf16"]
    live["h"] = H_BUF; live["final_state"] = ST
    if not C5: live["v_new"] = bf(32 * 128)
    snap("fla fwd_h")
    if C4:
        del live["w"]
        live.pop("u", None)
    if not C5: live["o"] = bf(32 * 128)
    snap("fla fwd_o")
    for k in ("g_cumsum", "Ai bf16", "w", "u", "h", "v_new"):
        live.pop(k, None)
    if C7: live["core_attn_out"] = bf(4096); snap("merge (late core_attn_out)")
    for k in [k for k in live if k not in ("x(layer in)", "mixed_qkvz", "ba", "core_attn_out", "z copy")]:
        del live[k]
    live["out_proj out"] = bf(4096); snap("out_proj")
    return trace

def mlp(flags):
    C3, M2, M3 = (f in flags for f in ("C3", "M2", "M3"))
    live = {}; trace = []
    def snap(tag): trace.append((tag, sum(live.values()), dict(live)))
    if not C3: live["x(layer in, model frame)"] = bf(4096)
    live["mlp in"] = bf(4096)
    live["gate_up"] = bf(24576); snap("gate_up_proj")
    if M3: del live["mlp in"]
    live["act"] = bf(12288); snap("silu_and_mul")
    if M2: del live["gate_up"]
    live["down out"] = bf(4096); snap("down_proj")
    return trace

def attn(flags):
    C3 = "C3" in flags
    live = {}; trace = []
    def snap(tag): trace.append((tag, sum(live.values()), dict(live)))
    live["x(layer in)"] = bf(4096); live["qkv"] = bf(10240); snap("qkv_proj")
    if C3: del live["x(layer in)"]
    live["q"] = bf(4096); live["k"] = bf(1024); live["gate"] = bf(4096); snap("qk norm rope gate")
    live["attn out"] = bf(4096); live["seg scratch (rc11, per call)"] = SCR; snap("attention (pth_seg)")
    del live["seg scratch (rc11, per call)"]
    live["gated"] = bf(4096); snap("sigmoid gate mul")
    live["o_proj out"] = bf(4096); snap("o_proj")
    return trace

def peak(tr): return max(tr, key=lambda t: t[1])

if __name__ == "__main__":
    if sys.argv[1:] == ["detail"]:
        for spec in (True, False):
            print("== GDN, %s ==" % ("prefill + spec-decode rows (sizing step)" if spec else "pure prefill"))
            for tag, s, live in gdn(set(), spec):
                print("  %-24s %7.0f MiB" % (tag, s))
        print("== MLP =="); [print("  %-24s %7.0f" % (t, s)) for t, s, _ in mlp(set())]
        print("== attention =="); [print("  %-24s %7.0f" % (t, s)) for t, s, _ in attn(set())]
        tag, s, live = peak(gdn(set(), True))
        print("peak", tag, round(s), {k: round(v) for k, v in live.items()})
        sys.exit()
    combos = [("C7",), ("C1", "C2", "C4", "C7"), ("C1", "C2", "C4", "C7", "M2"), ("C1", "C2", "C4", "C3", "C7"),
              ("C1", "C2", "C4", "C3", "C7", "M2"), ("C1", "C2", "C4", "C3", "C7", "C6", "M2"),
              ("C1", "C2", "C4", "C3", "C7", "C6", "M2", "C5"), (), ("C1",), ("C2",), ("C4",), ("C1", "C2"), ("C1", "C2", "C4"), ("C1", "C2", "C4", "C3"),
              ("C1", "C2", "C4", "C3", "M2"), ("C1", "C2", "C4", "C3", "C6"), ("C1", "C2", "C4", "C3", "C6", "M2"),
              ("C1", "C2", "C4", "C3", "C6", "M2", "M3"), ("C1", "C2", "C4", "C3", "C6", "M2", "C5"),
              ("C1", "C2", "C4", "C5"), ("C1", "C2", "C4", "C6"), ("C1", "C2", "C4", "C6", "M2")]
    base = max(peak(gdn(set(), True))[1], peak(mlp(set()))[1], peak(attn(set()))[1])
    for c in combos:
        f = set(c)
        gs, gp = peak(gdn(f, True)), peak(gdn(f, False))
        m, a = peak(mlp(f)), peak(attn(f))
        glob = max(gs[1], m[1], a[1])
        who = max([("GDN " + gs[0], gs[1]), ("MLP " + m[0], m[1]), ("attn " + a[0], a[1])], key=lambda t: t[1])[0]
        print("%-28s GDN(spec) %5.0f GDN(pure) %5.0f MLP %4.0f attn %4.0f | step peak %5.0f (%s) saved %4.0f MiB = %4.1f blocks"
              % ("+".join(c) or "current", gs[1], gp[1], m[1], a[1], glob, who, base - glob,
                 (base - glob) / 17.25))
