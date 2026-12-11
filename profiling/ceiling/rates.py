#!/usr/bin/env python3
"""Step-time models of one engine step under four rate regimes (CPU only).

Every regime returns the time of ONE engine step from the operator inventory and the step's shape:
  R   rows of the step (prefill tokens + decode rows)        S   sampled rows (decode rows + prompts that end here)
  P   causal query-key pairs per full-attention layer        Ps  pairs of the sampled rows (last layer under LL-DCE)
  C   context tokens whose KV the step reads (all sequences) Q   sequences in the step
  decode_only   the step has no prompt rows (sequential delta-rule FLOPs, GEMV rates)

Composition (all regimes but `current`): the operators of a step are dependent kernels and run one after another,
so the step time is the SUM over operators of max(FLOPs / rate, bytes / bandwidth) of each operator (roofline per
operator: compute and memory overlap inside a kernel, never across kernels). `fused_floor` gives the other extreme
(everything overlapped: max(total FLOPs / rate, total bytes / bandwidth)). Host work, launch gaps and the GPU idle
time between kernels are 0 in these regimes: they are the difference to `current`.

Regimes
  theoretical40  NOMINAL A100 40GB PCIe: 312 TF/s BF16 tensor core for every matmul (GEMM, attention, GDN chunk
                 dots), 1,555 GB/s HBM for every byte, compulsory bytes only
  theoretical80  NOMINAL A100 80GB PCIe (the pods): 312 TF/s, 1,935 GB/s
  empirical80    MEASURED-A100-80GB best sustained rate of each operator family (sources in MEASURED_RATES)
  empirical40    MODEL: empirical80 with every bandwidth-bound term scaled by the nominal HBM ratio 1555 / 1935 and
                 the compute rates unchanged (assumes the 250 W 40GB card sustains the pods' SM clock: UNKNOWN)
  sota80         empirical80 + the faster implementations the repository's notes name for an operator (fused
                 SwiGLU); every operator without such a note = empirical80 (UNKNOWN beyond it)
  current        MEASURED-A100-80GB step times of the serving engine (least-squares fit of the traced runs; no
                 operator split) -- what the system does today
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

R80 = "results/a100pod/"
HW = R80 + "20261210/hw_ceiling_pcie.json"
ATTN = R80 + "20261211-architecture/a100_pcie_host_prefill_fixed.json"
T2CP = R80 + "20261211-architecture/critical_path.csv"
BUBBLE = R80 + "20261210/bubble_bench_pcie_c7616.json"
GEMM_KEYS = {"mlp.gate_up_proj": "mlp.gate_up [24576,4096] x32", "mlp.down_proj": "mlp.down [4096,12288] x32",
             "linear_attn.in_proj_qkvz": "gdn.in_proj_qkvz [12288,4096] x24",
             "linear_attn.out_proj": "gdn.out_proj [4096,4096] x24", "self_attn.qkv_proj": "attn.qkv [10240,4096] x8",
             "self_attn.o_proj": "attn.o_proj [4096,4096] x8", "lm_head": "lm_head [248320,4096] x1"}
GDN_GROUP = ("linear_attn.conv1d", "linear_attn.post_conv_prep", "linear_attn.gated_delta_rule",
             "linear_attn.gated_rmsnorm")


def _load(rel):
    p = common.records_root() / rel
    return json.loads(p.read_text()) if p.exists() else None


def measured_rates() -> dict:
    """Best sustained rates measured on the pods (A100 80GB PCIe), each with its file."""
    hw = _load(HW) or {}
    at = _load(ATTN) or {}
    out = {"tag": common.MEASURED, "hbm_read_GBps": None, "pcie_h2d_GBps": None, "gemm": {}, "gemv": {}, "attn": [],
           "sources": {"hw": HW, "attention": ATTN, "t2_components": T2CP}}
    if hw:
        out["hbm_read_GBps"] = hw["hbm"]["read_GBps"]
        out["hbm_copy_GBps"] = hw["hbm"]["copy_GBps"]
        out["pcie_h2d_GBps"] = hw["pcie"]["pinned"]["h2d_GBps"]
        out["pcie_d2h_GBps"] = hw["pcie"]["pinned"]["d2h_GBps"]
        for op, key in GEMM_KEYS.items():
            out["gemm"][op] = {m: hw["gemm"].get(f"M={m} {key}", {}).get("TFLOPS") for m in (1088, 7616)}
            out["gemv"][op] = {m: hw["gemv"].get(f"M={m} {key}", {}).get("GBps") for m in (1, 2, 4)}
        out["decode_gemms_per_forward_ms"] = {m: hw["gemv"][f"M={m} all decode GEMMs per forward"]["ms"]
                                              for m in (1, 2, 4)}
    for s in at.get("shapes", []):
        n, c = s["query_rows"], s["context"]
        pairs = n * c + n * (n + 1) // 2
        out["attn"].append({"rows": n, "context": c, "ms": s["resident_ms"],
                            "TFLOPS": pairs * 4 * 256 * 16 / (s["resident_ms"] * 1e-3) / 1e12,
                            "note": "one full-attention layer, SEG-FA2 resident path incl. dequant and LSE merge; "
                                    "FLOPs = 4 x 256 x 16 per causal pair (MODEL count, measured time)"})
    out["attn"].sort(key=lambda r: r["rows"])
    return out


def t2_components() -> dict:
    """GPU-exclusive seconds by component in the prefill-carrying steps of the traced T2 run (rc11 base)."""
    p = common.records_root() / T2CP
    comp = {}
    if not p.exists():
        return comp
    import csv
    for r in csv.DictReader(open(p)):
        if r["phase"] in ("mixed", "prefill-only") and r["gpu_exclusive_s"]:
            comp[r["component"]] = comp.get(r["component"], 0.0) + float(r["gpu_exclusive_s"])
    return comp


class Regime:
    """Per-operator roofline step-time model over the production operators of the inventory."""

    def __init__(self, name, inv, *, tag, bf16, bw, gemm_rate=None, attn_rate=None, gdn_s_per_tok=None,
                 bw_scale=1.0, fused_swiglu=False, swiglu_gate_up_gain=0.0, note=""):
        self.name, self.tag, self.note = name, tag, note
        self.bf16, self.bw = bf16, bw * bw_scale
        self.attn_rate = attn_rate
        self.gdn_s_per_tok, self.bw_scale = gdn_s_per_tok, bw_scale
        self.fused_swiglu, self.swiglu_gain = fused_swiglu, swiglu_gate_up_gain
        ops = [o for o in inv["operators"] if o["loaded_in_production"] and o["block"] not in ("embed", "vision", "mtp")]
        self.ops = ops
        n = len(ops)
        self.aR, self.aS, self.pP, self.pS = (np.zeros(n) for _ in range(4))
        self.ftok, self.ftokd, self.fpair, self.w, self.act, self.ctx, self.st, self.scr, self.chs = \
            (np.zeros(n) for _ in range(9))
        self.kind = [o["kind"] for o in ops]
        self.serv = [o["serving_operator"] for o in ops]
        self.engine = [o["engine"] for o in ops]
        for j, o in enumerate(ops):
            fr = o["lldce_all_rows_fraction"]
            if o["rows"] == "sampled":
                self.aS[j] = 1
            elif fr is not None:
                self.aR[j], self.aS[j] = fr, 1 - fr
                self.pP[j], self.pS[j] = fr, 1 - fr
            else:
                self.aR[j] = 1
                self.pP[j] = 1
            f, d = o["flops"], o["dram_bytes"]
            self.ftok[j], self.fpair[j] = f["per_token"], f["per_pair"]
            self.ftokd[j] = f.get("per_token_decode", f["per_token"])
            self.w[j] = d["weights_read_per_step"]
            self.act[j] = d["act_read_per_token"] + d["act_write_per_token"]
            self.ctx[j] = d["ctx_read_per_context_token"] + d["ctx_write_per_context_token"]
            self.st[j] = 2 * d["state_read_write_per_sequence"]
            s = d.get("as_executed_seg_fa2_scratch_per_context_token")
            self.scr[j] = (s["write"] + s["read"]) if s else 0
            self.chs[j] = d.get("as_executed_chunk_states_per_token", 0)
        self.is_gemm = np.array([k == "gemm" for k in self.kind])
        self.is_attn = np.array([k == "attention" for k in self.kind])
        self.is_gdn = np.array([s in GDN_GROUP for s in self.serv])
        self.is_actmul = np.array([s == "mlp.act_mul" for s in self.serv])
        self.is_gateup = np.array([s == "mlp.gate_up_proj" for s in self.serv])
        self.tc = np.array([e == "bf16_tensor_core" for e in self.engine])
        self.g_lo = self.g_hi = None
        if gemm_rate is not None:               # gemm_rate = measured_rates() dict
            nan = float("nan")
            g = gemm_rate["gemm"]
            v = gemm_rate["gemv"]
            hb = gemm_rate["hbm_read_GBps"]
            self.g_lo = np.array([g.get(x, {}).get(1088) or nan for x in self.serv])
            self.g_hi = np.array([g.get(x, {}).get(7616) or nan for x in self.serv])
            self.g1, self.g2, self.g4 = (np.array([v.get(x, {}).get(k) or hb for x in self.serv]) for k in (1, 2, 4))

    # --------------------------------------------------------------------------------------------------------
    def op_terms(self, R, S, P, Ps, C, Q, decode_only=False, as_executed=False):
        rows = self.aR * R + self.aS * S
        prs = self.pP * P + self.pS * Ps
        ran = (rows > 0) | (prs > 0)
        F = (self.ftokd if decode_only else self.ftok) * rows + self.fpair * prs
        B = ran * (self.w + self.ctx * C + self.st * Q) + self.act * rows
        if as_executed and not decode_only:
            B = B + ran * self.scr * C + self.chs * rows
        return rows, prs, ran, F, B

    def step(self, R, S, P, Ps, C, Q, decode_only=False, breakdown=False, pf_rows=None):
        """pf_rows = prompt rows of the step (default: R, or 0 for a decode-only step)."""
        pf_rows = (0 if decode_only else R) if pf_rows is None else pf_rows
        rows, prs, ran, F, B = self.op_terms(R, S, P, Ps, C, Q, decode_only, as_executed=False)
        rate = np.where(self.tc, self.bf16, np.inf)
        bw = np.full(len(F), self.bw)
        if self.g_lo is not None:               # measured GEMM / GEMV rates by operator and row count (vectorised)
            lo, hi = self.g_lo, self.g_hi
            # rate between the two measured shapes: linear in M; below M = 1088 the M = 1088 rate (optimistic) and
            # the bandwidth of the M <= 4 GEMV measurement bound the time (MODEL interpolation)
            rg = np.where(rows >= 7616, hi, np.where(rows >= 1088, lo + (hi - lo) * (rows - 1088) / 6528.0, lo)) * 1e12
            gv = np.where(rows <= 1, self.g1, np.where(rows <= 2, self.g2, self.g4)) * 1e9 * self.bw_scale
            sel = self.is_gemm & ~np.isnan(lo)
            rate = np.where(sel & (rows > 4), rg, rate)
            bw = np.where(sel, gv, bw)
        if self.attn_rate is not None:
            rate[self.is_attn] = self.attn_rate(pf_rows)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.maximum(np.where(rate < np.inf, F / rate, 0.0), B / bw)
        t = np.where(ran, t, 0.0)
        if self.gdn_s_per_tok is not None and pf_rows > 0:
            # measured serving time of the GDN group (conv, prep, chunked delta rule, gated norm) per prompt token;
            # decode rows of the same step are inside that measurement (mixed steps of the T2 trace)
            t[self.is_gdn] = 0.0
            t_gdn = self.gdn_s_per_tok * pf_rows
        else:
            t_gdn = 0.0
        if self.fused_swiglu:
            t[self.is_actmul] = 0.0
            t[self.is_gateup] *= (1 - self.swiglu_gain)
        total = float(t.sum() + t_gdn)
        if not breakdown:
            return total
        fam = {}
        for j, x in enumerate(t):
            k = self.kind[j]
            key = {"gemm": "gemm", "attention": "attention", "recurrence": "gdn"}.get(k, "memory-bound")
            if self.is_gdn[j]:
                key = "gdn"
            fam[key] = fam.get(key, 0.0) + float(x)
        fam["gdn"] = fam.get("gdn", 0.0) + t_gdn
        return total, fam

    def fused_floor(self, R, S, P, Ps, C, Q, decode_only=False):
        rows, prs, ran, F, B = self.op_terms(R, S, P, Ps, C, Q, decode_only)
        return max(float((F * self.tc).sum()) / self.bf16, float(B.sum()) / self.bw)


def make_regimes(inv) -> dict:
    m = measured_rates()
    comp = t2_components()
    regs = {}
    A40, A80 = common.A100_40GB_PCIE, common.A100_80GB_PCIE
    regs["theoretical40"] = Regime("theoretical40", inv, tag=common.NOMINAL, bf16=A40["bf16_tensor_tflops"] * 1e12,
                                   bw=A40["hbm_GBps"] * 1e9, note="A100 40GB PCIe datasheet; compulsory bytes")
    regs["theoretical80"] = Regime("theoretical80", inv, tag=common.NOMINAL, bf16=A80["bf16_tensor_tflops"] * 1e12,
                                   bw=A80["hbm_GBps"] * 1e9, note="A100 80GB PCIe datasheet (the pods)")
    if not m["gemm"]:
        return regs

    best_attn = max(a["TFLOPS"] for a in m["attn"])
    pts = [(a["rows"], a["TFLOPS"]) for a in m["attn"] if a["context"] >= 100000]

    def attn_rate(rows):
        if rows <= 0:
            return best_attn * 1e12            # decode rows: the KV read bounds them anyway
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if rows >= xs[-1]:
            return max(ys[-1], best_attn) * 1e12
        return float(np.interp(rows, xs, ys)) * 1e12

    gdn_tok = None
    if comp.get("Gated DeltaNet"):
        gdn_tok = comp["Gated DeltaNet"] / 1238317.0   # T2 traced prefill-carrying tokens (compute_amplification)
    common_kw = dict(bf16=A80["bf16_tensor_tflops"] * 1e12, gemm_rate=m,
                     attn_rate=attn_rate, gdn_s_per_tok=gdn_tok)
    regs["empirical80"] = Regime("empirical80", inv, tag=common.MEASURED, bw=m["hbm_read_GBps"] * 1e9,
                                 note="best measured rate per operator family (A100 80GB PCIe pods)", **common_kw)
    regs["empirical40"] = Regime("empirical40", inv, tag=common.MODEL, bw=m["hbm_read_GBps"] * 1e9,
                                 bw_scale=A40["hbm_GBps"] / A80["hbm_GBps"],
                                 note="empirical80, bandwidth terms x 1555/1935 (nominal ratio), compute unchanged",
                                 **common_kw)
    kw_sota = dict(common_kw)
    if gdn_tok:
        # FlashInfer GDN on SM80: 1.439 vs 1.619 ms per layer at T = 7,616 (wall, A100 80GB PCIe, BUBBLE)
        kw_sota["gdn_s_per_tok"] = gdn_tok * 1.439 / 1.619
    regs["sota80"] = Regime("sota80", inv, tag=common.MODEL, bw=m["hbm_read_GBps"] * 1e9, fused_swiglu=True,
                            swiglu_gate_up_gain=1 - 13.91 / 15.13,
                            note="empirical80 + fused SwiGLU (packed gate/up: 15.13 -> 13.91 ms on the dev GPU, "
                                 "bit-identical, results/a100pod/20261211-profile-audit/packed_swiglu_rtx5080_ab.json; "
                                 "act_mul kernel removed) + FlashInfer GDN prefill (1.439 vs 1.619 ms per layer at "
                                 f"7,616 tokens, {BUBBLE}). GEMM and attention: no faster SM80 implementation in the "
                                 "repo's notes (UNKNOWN beyond measured)", **kw_sota)
    regs["_measured"] = m
    regs["_t2_components"] = comp
    return regs


class Current:
    """MEASURED step times of the serving engine (fit of a traced run, see traces.fit_step_model, no intercept)."""

    def __init__(self, fit: dict, name="current"):
        self.name, self.tag, self.fit = name, common.MEASURED + " (fit)", fit

    def step(self, R, S, P, Ps, C, Q, decode_only=False, D=0, dctx=0, pf_tok=0, pairs_pf=0):
        f = self.fit
        if decode_only:
            return f["d0"] + f["d_row"] * max(D - 1, 0) + f["d_ctx"] * dctx / 1e6
        return f["c_tok"] * pf_tok + f["c_pair"] * pairs_pf + f["c_dec"] * D


def fit_no_intercept(st) -> dict:
    """Prefill-carrying: dt = c_tok x tokens + c_pair x pairs + c_dec x decode rows; decode-only:
    dt = d0 + d_row x (rows - 1) + d_ctx x context [Mtok]. Attributed step times of a traced run."""
    rows = [r for r in st["rows"] if r["dt_attr"] < 3.0]
    pf = [r for r in rows if r["pf_tok"] >= 64]
    A = np.array([[r["pf_tok"], r["pairs"], r["dec_req"]] for r in pf], float)
    y = np.array([r["dt_attr"] for r in pf])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    dec = [r for r in rows if not r["pf_tok"] and r["dec_req"] and r["dt_attr"] < 0.08]
    B = np.array([[1.0, r["dec_req"] - 1, r["dec_ctx"] / 1e6] for r in dec])
    z = np.array([r["dt_attr"] for r in dec])
    d, *_ = np.linalg.lstsq(B, z, rcond=None)
    return {"run": st["run"], "c_tok": float(c[0]), "c_pair": float(c[1]), "c_dec": float(c[2]),
            "d0": float(d[0]), "d_row": float(d[1]), "d_ctx": float(d[2]),
            "prefill_steps": len(pf), "decode_steps": len(dec),
            "prefill_median_abs_rel_err": float(np.median(np.abs((y - A @ c) / y))),
            "decode_median_abs_rel_err": float(np.median(np.abs((z - B @ d) / z))),
            "prefill_sum_measured_s": float(y.sum()), "decode_sum_measured_s": float(z.sum())}
