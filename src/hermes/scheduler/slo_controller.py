"""Metric-exact SLO controller (HERMES scheduler feature S6, flag HERMES_SLO=1).

Why (measured + modelled):
- The official client scores TPOT per request as a MEAN: (t_last - t_first) / (n_tokens - 1), and TTFT/TPOT must
  stay <= 10x an interference-free single run. Short questions produce ~10-60 tokens. In stock vLLM a running cold
  prefill chunk (8192 tokens, ~0.5-2 s on an A100 at 100K-200K context) is scheduled ahead of requests admitted
  after it, so a short request that decodes next to it gets ~1 token per multi-second step: TPOT 27-70x single run
  in the A100 model (benchmarks/sim/a100_sim.py), 9x on the dev GPU (EXP-007).
- A fixed chunk cap or vLLM's fixed prefill cadence (`prefill_schedule_interval`) trades this blindly: too small
  wastes prefill throughput, too large breaks TPOT, and the right value depends on context length and GPU.

What it does, every scheduling step:
1. Online step-time model. Each step's wall time is regressed on its shape (prefill tokens, prefill attention work
   sum n*(start+n/2), decode count, decode context) with a ridge prior (A100 estimates). It self-calibrates on any
   GPU within tens of steps and predicts both mixed steps and a request's *own* single-run decode step time.
2. Per-request mean-TPOT invariant. For each decoding request i with n_i tokens after the in-flight step and first
   token at f_i, this step may last at most  Delta_i = tau_i * max(n_i - 1, 1) - (T_start - f_i),  tau_i = kappa * d_i
   (n_i - 1: the step's token may be a text-less EOS, which the client times but does not count), where d_i
   is the predicted batch-1 decode step at i's context. If every step respects min_i Delta_i, the client's mean TPOT
   of every request stays <= tau_i at *every* possible stopping point (EOS can come at any token). Decode-only steps
   (cheaper than tau) bank slack; prefill chunks spend it. Steady state: each step fills exactly tau with a prefill
   chunk, so decodes ride along with prefill instead of stalling it.
3. Prefill allowance = the largest token count whose predicted step time fits min_i Delta_i (quadratic in the chunk
   because attention cost grows with position); the step token budget is set to (#decodes + allowance) for this
   step only. Decodes are ordered first, running prefills shortest-remaining-first (protects TTFT of follow-up
   questions whose prefix is cached), and S5's reservation keeps room for cached waiting requests.
   Cold waiting documents are admitted in EDF order (deadline = arrival + 10 x predicted cold single-run prefill):
   in a burst, FCFS lets a short document wait behind long ones (max TTFT/single 22x in the model vs 6.5x).
4. TTFT pressure. When the projected TTFT of queued requests approaches the 10x bound (overload), kappa is raised
   from HERMES_SLO_KAPPA towards HERMES_SLO_KAPPA_MAX: the TPOT margin is spent to protect TTFT, never beyond it.

Pure scheduling: prompts, max_tokens, sampling and outputs are untouched; only *when* tokens are computed changes.
Fail-safe: any exception in the controller logs once and falls back to stock scheduling for that step.
"""
from __future__ import annotations

import collections
import itertools
import math
import os
import sys
import time

KAPPA = float(os.environ.get("HERMES_SLO_KAPPA", "4.5"))
KAPPA_MAX = float(os.environ.get("HERMES_SLO_KAPPA_MAX", "6.5"))
TTFT_TARGET = float(os.environ.get("HERMES_SLO_TTFT_TARGET", "6.0"))   # projected TTFT/single ratio that counts as pressure
# S7 overload stage (0 = off): when the projected TTFT ratio of the queue exceeds KAPPA_MAX, kappa follows it up to
# KAPPA_EMERG (both ratios are kept equal: the TPOT margin is spent only once TTFT has lost the same margin).
KAPPA_EMERG = float(os.environ.get("HERMES_SLO_KAPPA_EMERG", "0"))
SAFETY = float(os.environ.get("HERMES_SLO_SAFETY", "0.85"))           # fraction of the allowance the prediction may use
MARGIN_S = float(os.environ.get("HERMES_SLO_MARGIN_S", "0.003"))
MIN_PREFILL = int(os.environ.get("HERMES_SLO_MIN_PREFILL", "64"))
READY_MAX_TOKENS = int(os.environ.get("HERMES_SLO_READY_MAX_TOKENS", "4096"))
WINDOW = int(os.environ.get("HERMES_SLO_WINDOW", "64"))
T_MAX_S = float(os.environ.get("HERMES_SLO_TMAX_S", "0"))              # optional cap on any step (0 = off)
LOG_EVERY = int(os.environ.get("HERMES_SLO_LOG_EVERY", "500"))
TRACE = os.environ.get("HERMES_SLO_TRACE", "0") == "1"                # per-step plan/actual lines (dev diagnostics)
EDF = os.environ.get("HERMES_SLO_EDF", "1") == "1"                    # order cold waiting documents by TTFT deadline
EDF_FACTOR = float(os.environ.get("HERMES_SLO_EDF_FACTOR", "10"))      # deadline = arrival + factor * single-run TTFT
# S11 (2026-12-10 evening): order under overload. EDF keeps the worst TTFT ratio smallest while every deadline can
# still be met. Once one cannot, EDF serves the documents that have lost their bound first, and the ones behind them
# lose theirs too (domino). EDF_SHED: among the waiting cold documents, the largest set that can still start its
# answer within SHED_FACTOR x its own single-run prefill is served in deadline order (Moore-Hodgson 1968; a document
# and the waiting requests that share its prefix count as one job, weighted by its requests); the others follow in
# their own deadline order. With every deadline reachable the order is EXACTLY the EDF order. Nothing is dropped, delayed on
# purpose or answered differently: this is the order in which cold documents are prefilled, nothing else. A document
# that has waited SHED_MAX_WAIT_S is never moved back (the official client gives up after 3,600 s). 0 = off.
EDF_SHED = os.environ.get("HERMES_SLO_EDF_SHED", "0") == "1"
SHED_FACTOR = float(os.environ.get("HERMES_SLO_SHED_FACTOR", "10"))
SHED_MAX_WAIT_S = float(os.environ.get("HERMES_SLO_SHED_MAX_WAIT_S", "900"))
# SHED_SLACK: a document is called late only when the prediction puts it beyond (1 + slack) x its bound. The
# prediction is pessimistic on purpose (duty-cycle stretch, REF_PF_RATIO at the low end of the measured range), and a
# document moved back is lost for certain: with zero slack the order gives up a document at the boundary that plain
# EDF would have served in time (ctrl_sim, MODEL, burst of the 60 sample requests, 10 seeds: 588 / 600 with 15-16x
# TTFT on the moved document, 600 / 600 at <= 9.9x without S11). 0 = the behaviour of hermes:v1.3.2-rc8.
SHED_SLACK = float(os.environ.get("HERMES_SLO_SHED_SLACK", "0"))
BACKFILL = os.environ.get("HERMES_SLO_BACKFILL", "0") == "1"          # EASY backfill past a head that does not fit
BACKFILL_MAX = int(os.environ.get("HERMES_SLO_BACKFILL_MAX", "8"))     # requests moved ahead per step at most
# Uniform (stall-free) mixing: no step may last longer than the tightest per-token target tau_i, so every step carries
# every decode and no decode-only steps are needed to re-bank slack (Sarathi-Serve-style). Off = bank-and-spend.
UNIFORM = os.environ.get("HERMES_SLO_UNIFORM", "0") == "1"
# Short-tail sprint (I-12). vLLM's detokenizer primes a DecodeStream with the whole prompt, so the API process spends
# O(prompt) time (~15-50 ms for 70K-200K tokens, more under load) on a request's FIRST token; the tokens the engine
# produces meanwhile leave in the same SSE chunk. In a single run a 4-6 token answer is complete before its first
# text is sent: reference TPOT 0.4-8 ms (A100 2026-12-08), i.e. a 10x limit of 4-80 ms that no mixed step can meet.
# Sprint: while a short request (max_tokens <= SHORT_MAX) has produced fewer than SPRINT_N tokens and started less than
# SPRINT_T s ago, every step decodes ONLY the sprinting requests (~13 ms each, like the single run), so its tail is
# generated at single-run speed. Other decodes pause a few steps (their own allowance pays for it); no prefill runs.
SPRINT_N = int(os.environ.get("HERMES_SLO_SPRINT", "0"))               # 0 = off; tokens per short request to sprint
SPRINT_T = float(os.environ.get("HERMES_SLO_SPRINT_T", "0.4"))         # max sprint duration per request (s)
# S7 sprint guard (0 = v1.3.0: the sprint is taken whatever the other decodes can afford). With the guard a sprint
# step is exclusive only while every other decode's mean-TPOT allowance covers it; otherwise the step decodes EVERY
# running decode (still no prefill), so no request is paused beyond its allowance (image audit 2026-12-10, R3).
SPRINT_GUARD = os.environ.get("HERMES_SLO_SPRINT_GUARD", "0") == "1"
# S10: the guard also counts the step that decodes the paused request after the sprint step (0 = S7 guard as shipped
# in the rc images up to v1.3.2-rc4).
SPRINT_GUARD_NEXT = os.environ.get("HERMES_SLO_SPRINT_GUARD_NEXT", "0") == "1"
SHORT_MAX = int(os.environ.get("HERMES_SLO_SHORT_MAX", "128"))         # max_tokens that marks a short request
# Overcommit admission (I-13). vLLM admits a waiting request only if its WHOLE prompt fits in the free blocks now
# (scheduler_reserve_full_isl). With 70K-200K documents and a ~350K-token pool, the next document then waits until a
# decoding summary finishes (W03 A100: 40 s of 185 s with requests waiting and no prefill, KV 60-90% used). Credit:
# blocks that running decodes own alone come back when they finish (bounded by max_tokens), so a document is
# admitted when  need <= free + sum(freeable of decodes) - outstanding(running prefills) - reserve, and its prefill
# is paced to the blocks actually free (it pauses instead of preempting while decodes drain). Progress invariant:
# outstanding prefill need never exceeds what free + finishing decodes return; with no decode running, vLLM's own
# behaviour applies unchanged.
# Upper bound on the predicted single-request decode step used for the TPOT target (A100: 12-15 ms at 0-262K
# context; a fit polluted by stalls must not loosen the per-token allowance beyond kappa x this).
DEC_CAP_S = float(os.environ.get("HERMES_SLO_DEC_CAP_S", "0.04"))
# S10 (2026-12-10 evening): the batch-1 decode step that the TPOT target is a multiple of comes from the lower
# quantile DEC_REF_Q of the observed decode-only steps (StepModel.decode_ref), never above the least-squares fit.
# 0 = off = the fit alone (v1.3.0 .. v1.3.2-rc4 behaviour).
DEC_REF_Q = float(os.environ.get("HERMES_SLO_DEC_REF_Q", "0"))
DEC_REF_MIN = int(os.environ.get("HERMES_SLO_DEC_REF_MIN", "16"))
OVERCOMMIT = os.environ.get("HERMES_SLO_OVERCOMMIT", "0") == "1"
OC_RESERVE = int(os.environ.get("HERMES_SLO_OC_RESERVE", "2"))         # blocks kept per running request
# recompute-debt-aware victim: the running prefill with the fewest computed tokens is the last running request
VICTIM_MIN_DEBT = os.environ.get("HERMES_SLO_VICTIM_MIN_DEBT", "0") == "1"
# I-19 full-chunk banking. Measured (A100 80GB PCIe, 2026-12-10): a step that carries prefill tokens costs a fixed
# ~20 ms + ~0.25 ms per 1000 tokens of cached context on top of its tokens (eager forward + the SEG-FA2 path
# dequantizes the request's whole int8 context in every attention layer of every step), i.e. 35-70 ms at 60-200K
# tokens, while a decode-only step (CUDA graph) costs 14-18 ms. Spending the TPOT allowance as soon as it covers
# MIN_PREFILL tokens gives ~0.1 s steps of 500-1000 tokens that pay the fixed cost every time (w03-next-i18-sib-1:
# 660 of 748 mixed steps carried < 2K tokens). With BANK the controller runs decode-only steps until the allowance
# covers the whole chunk (>= BANK_FRAC of what could be scheduled), then one full step: same mean TPOT bound, fewer
# fixed costs. BANK_MAX bounds a banking run (model misprediction, a binding request that never banks enough).
BANK = os.environ.get("HERMES_SLO_BANK", "0") == "1"
BANK_FRAC = float(os.environ.get("HERMES_SLO_BANK_FRAC", "0.9"))
BANK_MAX = int(os.environ.get("HERMES_SLO_BANK_MAX_STEPS", "32"))
# I-18: pace the prefill by the free blocks also when no decode is running (see oc_must_pace)
OC_PACE_IDLE = os.environ.get("HERMES_SLO_OC_PACE_IDLE", "0") == "1"
OC_IDLE_WAIT_S = float(os.environ.get("HERMES_SLO_OC_IDLE_WAIT_S", "2.0"))
# KV-pressure kappa (I-15). In a saturated long-document burst the KV pool (~350K tokens under the 24 GiB cap) holds
# ~2 documents; a 1200-token summary decoding at the TPOT allowance (kappa x ~14 ms) keeps its document's blocks for
# ~2 min, so the next document's prefill stalls on KV (W03 v1.2.2oc: 57 s of 216 s, pool 97-99% used, decode-only).
# When the prefill work in front (running prefills' outstanding blocks + the next cold waiting document) does not fit
# the free pool and a long decode owns blocks alone, kappa drops to KAPPA_KV: summaries ride shorter mixed steps and
# release their blocks sooner. Only makes steps shorter (TPOT targets tighter, never looser). 0 = off.
KAPPA_KV = float(os.environ.get("HERMES_SLO_KAPPA_KV", "0"))
# S7 margin keeping (2026-12-10, after v1.3.0 failed the official evaluation on SLO with 57% attainment;
# docs/forensics/v130_official_failure/README.md). Defaults keep the v1.3.0 behaviour bit for bit.
# REF_STEP_RATIO: the client's limit is 10x the REFERENCE server's TPOT, the controller's tau is kappa x OUR batch-1
#   decode step. Measured on the A100 80GB PCIe pod (2026-12-10): our step 15.8-16.4 ms per summary token against
#   13.3-14.2 ms client TPOT of the BF16/BF16 reference (ratio 0.81-0.90). With kappa 9.0-9.5 a request paced for its
#   whole answer ends at 10.0-11.7x the reference: over the limit by construction. tau = kappa x REF_STEP_RATIO x step
#   makes kappa a multiple of the reference's TPOT.
REF_STEP_RATIO = float(os.environ.get("HERMES_SLO_REF_STEP_RATIO", "1.0"))
# S12 (2026-12-10 21:30 KST). Official Q&A: the SLO reference is the organizers' Baseline, every request ALONE and
# COLD, without the 24 GiB cap, judged per request. So both limits are anchored to that reference, per request:
#   TPOT  REF_DEC0 + REF_DEC_CTX x (context in Mtok) is the reference's TPOT, OWN_CAL0 + OWN_CAL_CTX x context our own
#         batch-1 decode step ON THE SAME GPU (calibration pair). Their quotient replaces the constant REF_STEP_RATIO:
#         tau = kappa x (reference TPOT / own step at this context) x own step as measured online, i.e. kappa is a
#         multiple of the reference's TPOT of THIS request on whatever GPU runs (both stacks scale with the GPU).
#         Measured, uncapped BF16 baseline, per-request cold: A100 80GB PCIe 2026-12-10 0.01186 + 0.01986 c (10 long
#         answers, 71K-208K tokens, residual <= 0.5%); A100-SXM4 2026-12-08 0.01148 + 0.01842 c. Own step on the PCIe
#         pod (v1.3.0 source build, 1 row): 0.01344 + 0.0126 c. Quotient 0.93 at 71K .. 0.99 at 208K (S7 assumed 0.85
#         from steps with 1-2 rows and larger contexts). REF_DEC0 = 0 = off (S7's constant).
#   TTFT  REF_PF_RATIO = reference cold TTFT / our own cold prefill of the same prompt (measured 1.12-1.22 on the
#         PCIe pod: our prefill is faster). It scales the single-run time every TTFT deadline is a multiple of (EDF
#         order, S11 feasibility, the projection that drives kappa). 1.0 = our own prefill time (tighter than the rule).
REF_DEC0 = float(os.environ.get("HERMES_SLO_REF_DEC0", "0"))
REF_DEC_CTX = float(os.environ.get("HERMES_SLO_REF_DEC_CTX", "0"))
OWN_CAL0 = float(os.environ.get("HERMES_SLO_OWN_CAL0", "0.01344"))
OWN_CAL_CTX = float(os.environ.get("HERMES_SLO_OWN_CAL_CTX", "0.0126"))
REF_PF_RATIO = float(os.environ.get("HERMES_SLO_REF_PF_RATIO", "1.0"))
# REF_ABS (with REF_DEC0 > 0): tau = kappa x the reference line itself, not carried by our own measured step. For
# configs whose decode step is not a plain one-token step (speculative decoding: one step verifies 1 + k tokens and
# runs the draft, so "own step / calibrated own step" is no longer the GPU's speed factor). Exact on the calibration
# GPU; on a GPU that is x% slower the pacing is x% tighter than kappa (safe side), on a faster one x% looser.
REF_ABS = os.environ.get("HERMES_SLO_REF_ABS", "0") == "1"


# Tokens one decoding request takes from a step's token budget: 1, or 1 + k with speculative decoding (vLLM schedules
# the k draft tokens of a request next to its last sampled token; a budget counted in rows would cut the drafts or
# leave rows out). Set by the schedule wrapper from the scheduler's own `num_spec_tokens` before every plan.
_DEC_TOK = [1]


def dec_budget(decodes) -> int:
    """Budget tokens of these decode rows for one step."""
    return _DEC_TOK[0] * len(decodes)


def ref_ratio(c_mtok: float) -> float:
    """Reference TPOT / our own batch-1 decode step for a request with c_mtok of context (S12), else S7's constant."""
    if REF_DEC0 > 0:
        return min(max((REF_DEC0 + REF_DEC_CTX * c_mtok) / (OWN_CAL0 + OWN_CAL_CTX * c_mtok), 0.5), 1.5)
    return REF_STEP_RATIO
# READY_FIRST: a waiting request that needs only its own short remainder (prefix already on the GPU) is served as
#   soon as the TPOT allowance covers that remainder; without it, full-chunk banking (I-19) makes it wait for up to
#   BANK_MAX decode-only steps and then ride a full chunk of another document (~0.5 s + 0.6-1.6 s on an A100).
READY_FIRST = os.environ.get("HERMES_SLO_READY_FIRST", "0") == "1"
# T_MAX_S (above) now also bounds prefill-only steps: a request that arrives with its prefix cached waits for the
#   steps in flight (the engine launches step k+1 before it waits for step k: up to two), i.e. up to 2 x 1.6 s at 200K
#   tokens of context with 7,616-token chunks. T_MAX_FLOOR: never shrink a chunk below this many tokens for the cap.
T_MAX_FLOOR = int(os.environ.get("HERMES_SLO_TMAX_FLOOR", "1088"))   # one KV page: a smaller chunk cannot end on a page boundary
# S8 margin parity (2026-12-10 evening; default off = S7 law). The S7 pressure law reaches KAPPA_MAX when the projected
# TTFT ratio is only TTFT_TARGET (candidate: kappa 6.5 at a projected TTFT of 4x): it spends more of the TPOT margin
# than the TTFT margin it protects. Both limits are 10x of an unpublished reference, so the robust operating point
# keeps the two ratios EQUAL: kappa = clamp(projected worst TTFT ratio, KAPPA, KAPPA_MAX). Below KAPPA nothing is
# under pressure and decodes keep the small floor; above KAPPA_MAX the load exceeds what both margins can absorb and
# only TTFT keeps growing (capacity, not policy). PARITY_DUTY: the projection of the queue's prefill time is divided
# by the prefill duty cycle 1 - 1/(kappa x REF_STEP_RATIO) while a long decode runs (the queue advances only in the
# part of each tau that the decode leaves), so kappa reacts before the waiting time has accumulated.
KAPPA_PARITY = os.environ.get("HERMES_SLO_KAPPA_PARITY", "0") == "1"
PARITY_GAIN = float(os.environ.get("HERMES_SLO_PARITY_GAIN", "1.0"))
PARITY_DUTY = os.environ.get("HERMES_SLO_PARITY_DUTY", "1") == "1"
# S9 late binding (2026-12-10 evening; 0 = off = the stock pipeline). vLLM schedules step k+1 while step k runs
# (batch queue of 2), so step k+1 is planned at the START of step k: a request that arrives during k is first seen
# when k+2 is planned and waits for the rest of k AND all of k+1 (two prefill chunks: up to 2 x T_MAX_S). When the
# step in flight still has more than DEFER_S to run, the next plan is deferred: schedule() returns an empty step
# (token budget 0, the path vLLM itself takes when paused or when nothing fits), the engine blocks on step k, and
# k+1 is planned when k has finished, with every arrival and every token of k known. A request then waits for at
# most ONE long step. Decode-only steps (~15 ms < DEFER_S) keep the overlapped pipeline. Cost: the plan + launch of
# a long step is no longer overlapped with the previous one (a few ms per >= DEFER_S step).
DEFER_S = float(os.environ.get("HERMES_SLO_DEFER_S", "0"))

# S14 burst settle (2026-12-11 evening; default off). A100 80GB PCIe, rc6 T2 (results/a100pod/20261211-rc6-final/
# release-burst): the first request of the 60-request burst that became visible (book 5, 144,726 tokens, cold
# reference TTFT 21.5 s) found the engine idle, so its prefill started before the rest of the burst had been tokenized
# (54 of 60 were waiting 2.0 s later). EDF orders only requests that have not started, so book 5 ran first (TTFT
# 0.95x) and every book with a nearer bound waited ~20 s longer; book 147 (16.5 s reference) ended at 8.27x. With
# SETTLE_QUIET_S > 0, an IDLE engine (nothing running) does not start new work while requests are still becoming
# visible: it waits until no new request has appeared for SETTLE_QUIET_S, at most SETTLE_MAX_S after the oldest
# waiting request became visible, so EDF sees the burst. An isolated arrival pays SETTLE_QUIET_S once; a busy engine
# is never held. Empty steps, as S9 and the I-18 idle wait already produce. Scheduling only.
SETTLE_QUIET_S = float(os.environ.get("HERMES_SLO_SETTLE_QUIET_S", "0"))
SETTLE_MAX_S = float(os.environ.get("HERMES_SLO_SETTLE_MAX_S", "2.5"))
# only a long cold prefill is held back (a cached follow-up or a short prompt costs little GPU time when it goes first)
SETTLE_MIN_TOKENS = int(os.environ.get("HERMES_SLO_SETTLE_MIN_TOKENS", "32768"))

STATS = collections.Counter()


def _log(msg):
    print(f"[hermes] (pid {os.getpid()}) slo: {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Step-time model
# ----------------------------------------------------------------------------------------------------------------
class StepModel:
    """t_decode = b0 + b1*n_dec + b2*C        (C = decode context, Mtok)
       t_mixed  = c0 + c1*n_tok + c2*A + c3*C  (n_tok in Ktok, A = sum n*(start+n/2) in Gtok^2)
    Fitted by least squares on recent observations plus prior pseudo-observations (A100 estimates)."""

    PRIOR_DEC = (0.0162, 0.0002, 0.0126)
    PRIOR_MIX = (0.020, 0.0735, 0.84, 0.0126)

    def __init__(self, window=400, refit_every=8):
        self.dec = list(self.PRIOR_DEC)
        self.mix = list(self.PRIOR_MIX)
        self.obs_dec = collections.deque(maxlen=window)
        self.obs_mix = collections.deque(maxlen=window)
        self.refit_every, self.n_new = refit_every, 0
        self.err = collections.deque(maxlen=200)   # relative prediction errors, for logging
        self.dec_scale = None                       # lower-quartile decode step / prior shape (decode_ref)

    @staticmethod
    def _prior_points_dec():
        return [(1, n, c) for n in (1, 2, 4, 16) for c in (0.0, 0.1, 0.4)]

    @staticmethod
    def _prior_points_mix():
        return [(1, k, a, c) for k in (0.5, 2, 8) for a in (0.0, 0.5, 2.0) for c in (0.0, 0.2)]

    def predict_decode(self, n_dec, c_mtok):
        b = self.dec
        return b[0] + b[1] * n_dec + b[2] * c_mtok

    def decode_ref(self, c_mtok):
        """Batch-1 decode step for the TPOT TARGET (tau): the smaller of the least-squares fit and a lower-quartile
        estimate. The reference's TPOT is an undisturbed decode step. The fit is a mean: a decode-only step that is
        booked together with the launch of the next prefill chunk (0.1-0.15 s on the engine thread) raises it when
        such steps are frequent, i.e. exactly where prefill is sustained under a long answer and the target binds
        (ctrl_sim 2026-12-10, MODEL: fit at 1.4-1.9x the true step, 4.6x on a GPU slower than the prior, so a
        kappa of 6 paced at 8-11x). The lower quartile of observed / prior-shape does not move until three quarters
        of the decode-only steps are disturbed. A target that is too low only costs prefill share."""
        t = self.predict_decode(1, c_mtok)
        if DEC_REF_Q > 0 and self.dec_scale is not None:
            b = self.PRIOR_DEC
            t = min(t, self.dec_scale * (b[0] + b[1] + b[2] * c_mtok))
        return t

    def predict(self, n_pf, attn_g, n_dec, c_mtok):
        if n_pf <= 0:
            return self.predict_decode(n_dec, c_mtok)
        c = self.mix
        mixed = c[0] + c[1] * (n_pf + n_dec) / 1000.0 + c[2] * attn_g + c[3] * c_mtok
        return max(mixed, self.predict_decode(n_dec, c_mtok))

    def prefill_time(self, start, n, budget):
        """Predicted time to prefill n tokens from position start alone, in chunks of `budget`."""
        if n <= 0:
            return 0.0
        c = self.mix
        chunks = math.ceil(n / max(budget, 1))
        return chunks * c[0] + c[1] * n / 1000.0 + c[2] * n * (start + n / 2.0) / 1e9

    def max_prefill(self, allow, n_dec, c_mtok, start, cap):
        """Largest n <= cap with predict(n, n*(start+n/2), ...) <= allow (closed form, attention is quadratic in n)."""
        c = self.mix
        rest = allow - (c[0] + c[1] * n_dec / 1000.0 + c[3] * c_mtok)
        if rest <= 0:
            return 0
        a2, a1 = c[2] / 2e9, c[1] / 1000.0 + c[2] * start / 1e9
        if a2 > 0:
            n = (-a1 + math.sqrt(a1 * a1 + 4 * a2 * rest)) / (2 * a2)
        else:
            n = rest / a1 if a1 > 0 else cap
        return max(0, min(cap, int(n)))

    def observe(self, n_pf, attn_g, n_dec, c_mtok, dt):
        if dt <= 0 or dt > 120:
            return
        pred = self.predict(n_pf, attn_g, n_dec, c_mtok)
        self.err.append((dt - pred) / dt)
        if n_pf > 0:
            self.obs_mix.append(((1.0, (n_pf + n_dec) / 1000.0, attn_g, c_mtok), dt))
        else:
            self.obs_dec.append(((1.0, float(n_dec), c_mtok), dt))
        self.n_new += 1
        if self.n_new >= self.refit_every:
            self.n_new = 0
            self._refit()

    def _refit(self):
        import numpy as np
        for obs, prior_pts, coef_name in ((self.obs_dec, self._prior_points_dec(), "dec"),
                                          (self.obs_mix, self._prior_points_mix(), "mix")):
            if not obs:
                continue
            coef = getattr(self, coef_name)
            X = [list(x) for x, _ in obs]
            y = [t for _, t in obs]
            # prior pseudo-observations at the current coefficients' scale: keep the fit well-posed when the
            # observed shapes do not span every feature (e.g. no decode context yet)
            prior = list(self.PRIOR_DEC if coef_name == "dec" else self.PRIOR_MIX)
            w = 0.3
            for p in prior_pts:
                X.append([w * v for v in p])
                y.append(w * sum(a * b for a, b in zip(p, prior)))
            Xa, ya = np.asarray(X), np.asarray(y)
            sol, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
            # Trimmed refit: stalls that are not the step's own cost (host-tier transfers, GC, the first step after
            # an idle period) show up as steps 3-60x slower than their shape predicts (A100 w03-v106: decode-only
            # steps of 0.24-1.2 s early in the run pushed the single-decode prediction to 0.2 s, kappa x that = 1.9 s
            # per-token allowance, so next-sentence answers got 0.6 s mixed steps). Drop points > 2x the fit, refit.
            for _ in range(2):
                pred = Xa @ sol
                keep = ya <= 2.0 * np.maximum(pred, 1e-3) + 0.01
                if keep.all() or keep.sum() < Xa.shape[1] + 2:
                    break
                sol, *_ = np.linalg.lstsq(Xa[keep], ya[keep], rcond=None)
            new = [max(float(v), 0.0) for v in sol]
            if new[0] <= 0:
                new[0] = coef[0]
            setattr(self, coef_name, new)
            if coef_name == "dec" and DEC_REF_Q > 0:
                b = self.PRIOR_DEC
                r = sorted(t / (b[0] + b[1] * x[1] + b[2] * x[2]) for x, t in obs)
                self.dec_scale = r[int(DEC_REF_Q * (len(r) - 1))] if len(r) >= DEC_REF_MIN else None

    def summary(self):
        e = sorted(abs(x) for x in self.err)
        med = e[len(e) // 2] if e else float("nan")
        return {"dec": [round(v, 5) for v in self.dec], "mix": [round(v, 5) for v in self.mix],
                "n_dec_obs": len(self.obs_dec), "n_mix_obs": len(self.obs_mix), "median_abs_rel_err": round(med, 3),
                "dec_ref_ms": round(1000 * self.decode_ref(0.1), 2), "dec_fit_ms": round(1000 * self.predict_decode(1, 0.1), 2)}


# ----------------------------------------------------------------------------------------------------------------
# Controller state (one per Scheduler)
# ----------------------------------------------------------------------------------------------------------------
class _State:
    def __init__(self):
        self.model = StepModel()
        self.first: dict[str, float] = {}           # request id -> monotonic time its first token was observed
        self.pending = collections.deque()          # (scheduler_output, t_sched, features, pred, emit_ids)
        self.last_update = 0.0
        self.kappa = KAPPA
        self.failed = False
        self.oc_idle_t0 = None                      # I-18: first step a prefill could not advance with no decode
        self.bank_run = 0            # consecutive banking (decode-only) steps, I-19
        self.shed_shared: dict = {}  # S11: (request id, document leader id) -> shared prefix tokens
        self.seen: dict[str, float] = {}             # S14: request id -> monotonic time it was first waiting
        self.settle_t0 = None                        # S14: start of the current idle period with waiting work
        self.settle_why = ""                         # S14: last decision (hold / quiet / max / short_head / busy / empty)
        self.settle_ep = None                        # S14: [start, steps, waiting at start] of the current hold

    def inflight_end(self, now):
        if not self.pending:
            return now
        return max(now, self.last_update + sum(p[3] for p in self.pending))

    def inflight_tokens(self, rid):
        return sum(1 for p in self.pending if rid in p[4])

    def inflight_remaining(self, now):
        """Predicted time until every step in flight has finished. The first one started when it was scheduled or
        when the step before it ended, whichever is later (after an idle period last_update is old)."""
        if not self.pending:
            return 0.0
        return max(0.0, max(self.pending[0][1], self.last_update) + sum(p[3] for p in self.pending) - now)


def settle_note(st: _State, sched, now) -> None:
    """S14: remember when each waiting request was first seen by the scheduler (frontend done)."""
    seen = st.seen
    for r in itertools.islice(sched.waiting, WINDOW):
        if r.request_id not in seen:
            seen[r.request_id] = now
    if len(seen) > 4 * WINDOW + 256:
        live = {r.request_id for r in sched.waiting} | {r.request_id for r in sched.running}
        for k in [k for k in seen if k not in live]:
            del seen[k]


def settle_hold(st: _State, sched, now) -> bool:
    """S14: True when the engine is idle and the waiting set is still growing (see SETTLE_QUIET_S)."""
    if sched.running or not sched.waiting:
        st.settle_t0 = None
        st.settle_why = "busy" if sched.running else "empty"
        return False
    head = list(itertools.islice(sched.waiting, WINDOW))
    times = [st.seen.get(r.request_id, now) for r in head]
    if st.settle_t0 is None:
        st.settle_t0 = min(times)               # the idle period with waiting work began (bound for this hold)
    if now - min(st.settle_t0, min(times)) >= SETTLE_MAX_S:
        st.settle_why = "max"
        return False
    if now - max(times) >= SETTLE_QUIET_S:
        st.settle_why = "quiet"
        return False
    if EDF:
        edf_reorder(st, sched, now, time.time())
        head = list(itertools.islice(sched.waiting, 1))
    # the request the stock scheduler would start now (EDF / cache-aware order already applied): hold only when it
    # would commit the GPU to a long cold prefill
    r = head[0]
    if r.num_prompt_tokens - expected_hit(sched, r) < SETTLE_MIN_TOKENS:
        st.settle_why = "short_head"
        return False
    st.settle_why = "hold"
    return True


def settle_episode(st: _State, sched, now, held: bool) -> None:
    """S14 runtime evidence: one log line per hold episode (start -> release), with the reason of the release."""
    if held:
        if st.settle_ep is None:
            st.settle_ep = [now, 0, len(sched.waiting)]
        st.settle_ep[1] += 1
        return
    if st.settle_ep is None:
        return
    t0, n, w0 = st.settle_ep
    st.settle_ep = None
    STATS["settle_episodes"] += 1
    head = next(iter(sched.waiting), None)
    hid = getattr(head, "request_id", "-")
    htok = getattr(head, "num_prompt_tokens", 0)
    _log(f"settle: held {now - t0:.3f}s steps={n} waiting {w0}->{len(sched.waiting)} running={len(sched.running)} "
         f"release={st.settle_why} head={hid} head_tokens={htok}")


def defer_next_step(st: _State, now) -> bool:
    """S9: True when the next step should not be planned yet (a step with more than DEFER_S left is in flight)."""
    return DEFER_S > 0 and st.inflight_remaining(now) > DEFER_S


def step_shape(sched, out):
    """(n_pf, attn_g, n_dec, c_mtok, emit_ids) of a scheduler output, after vLLM advanced num_computed_tokens."""
    n_pf, attn, n_dec, ctx, emit = 0, 0.0, 0, 0, set()
    for rid, n in out.num_scheduled_tokens.items():
        r = sched.requests.get(rid)
        if r is None:
            continue
        start = r.num_computed_tokens - n
        if start < r.num_prompt_tokens:                       # prefill (possibly finishing the prompt)
            n_pf += n
            attn += n * (start + n / 2.0)
            if r.num_computed_tokens >= r.num_prompt_tokens:
                emit.add(rid)
                if n == 1 and start > 0:
                    # a prompt finished by a 1-token chunk: its attention rows look like decode rows to the backend
                    STATS["prefill_tail1"] += 1
                    if STATS["prefill_tail1"] <= 20:
                        _log(f"prefill finished by a 1-token chunk: {rid} (prompt {r.num_prompt_tokens})")
        else:
            n_dec += 1
            ctx += start
            emit.add(rid)
    return n_pf, attn / 1e9, n_dec, ctx / 1e6, emit


def ready_remainders(sched):
    from vllm.v1.request import RequestStatus
    out = []
    probe = sched.kv_cache_manager.get_num_cached_tokens
    for req in itertools.islice(sched.waiting, WINDOW):
        if req.status != RequestStatus.WAITING or req.num_computed_tokens:
            continue
        rem = req.num_prompt_tokens - probe(req)
        if 0 < rem <= READY_MAX_TOKENS:
            out.append((req, rem))
    return out


def expected_hit(sched, req) -> int:
    """Prompt tokens a waiting request will not have to compute: its current prefix-cache hit, or the junction a
    running prefill of the same document will leave cached (S3 holds it until then)."""
    hit = 0
    try:
        hit = sched.kv_cache_manager.get_num_cached_tokens(req)
    except Exception:  # noqa: BLE001
        pass
    try:
        from hermes.scheduler import prefix_defer
        owner, junction = prefix_defer.find_inflight_owner(sched, req)
        if owner is not None:
            hit = max(hit, junction)
    except Exception:  # noqa: BLE001
        pass
    return min(hit, req.num_prompt_tokens - 1)


def shed_order(st: _State, sched, head, order, now, wall_now):
    """S11: `order` (slots of `head` in EDF order) with the documents that cannot meet their bound any more moved
    behind those that can. Returns `order` itself when every bound is reachable."""
    from hermes.scheduler.prefix_defer import shared_hash_blocks
    model, b = st.model, sched.max_num_scheduled_tokens
    hbs = getattr(sched, "hash_block_size", None) or getattr(getattr(sched, "cache_config", None), "block_size", 0)
    # a long decode shares every tau with the prefill: the queue advances at the duty cycle of the kappa in force
    stretch = 1.0
    if PARITY_DUTY and any(r.num_computed_tokens >= r.num_prompt_tokens
                           and (getattr(getattr(r, "sampling_params", None), "max_tokens", None) is None
                                or r.sampling_params.max_tokens > SHORT_MAX) for r in sched.running):
        stretch = 1.0 / max(1.0 - 1.0 / max(st.kappa * ref_ratio(0.1), 1.01), 0.25)
    t = st.inflight_remaining(now)                  # time until the GPU is free for the first waiting document
    for r in sched.running:
        left = r.num_prompt_tokens - r.num_computed_tokens
        if left > 0:
            t += stretch * model.prefill_time(r.num_computed_tokens, left, b)
    jobs, by_doc = [], {}
    for i in order:
        r = head[i]
        h = getattr(r, "block_hashes", None) or ()
        single = REF_PF_RATIO * model.prefill_time(0, r.num_prompt_tokens, b)
        due = r.arrival_time + SHED_FACTOR * single - wall_now
        j = by_doc.get(h[0]) if h else None
        if j is None:
            hit = expected_hit(sched, r)
            p0 = stretch * model.prefill_time(hit, r.num_prompt_tokens - hit, b)
            j = {"slots": [i], "p0": p0, "p": p0, "due": due, "arrival": r.arrival_time, "lead": h,
                 "rid": r.request_id, "bound": SHED_FACTOR * single}
            jobs.append(j)
            if h:
                by_doc[h[0]] = j
        else:                                       # served from the document's cache: only its own tail is computed
            ck = (r.request_id, j["rid"])
            shared = st.shed_shared.get(ck)
            if shared is None:                      # block hashes never change: compare once per pair
                if len(st.shed_shared) >= 4096:
                    st.shed_shared.clear()
                shared = st.shed_shared[ck] = min(shared_hash_blocks(h, j["lead"]) * hbs, r.num_prompt_tokens - 1)
            j["slots"].append(i)
            j["p"] += stretch * model.prefill_time(shared, r.num_prompt_tokens - shared, b)
            j["arrival"] = min(j["arrival"], r.arrival_time)
    kept, late = [], []
    for j in sorted(jobs, key=lambda j: j["due"]):
        kept.append(j)
        over = t + j["p0"] - j["due"]       # the document itself decides (its questions are short and arrive later)
        t += j["p"]
        if over <= SHED_SLACK * j["bound"]:
            continue
        # one job leaves: among those whose removal puts this one back on time (this one always does), the one
        # that costs the most GPU time per request. Jobs that have waited SHED_MAX_WAIT_S stay.
        cand = [k for k in kept if (k is j or k["p"] >= over) and wall_now - k["arrival"] < SHED_MAX_WAIT_S]
        if not cand:
            continue
        v = max(cand, key=lambda k: (k["p"] / len(k["slots"]), k["due"]))   # ties: the one found late (latest bound)
        kept.remove(v)
        late.append(v)
        t -= v["p"]
    if not late:
        return order
    STATS["shed_reorders"] += 1
    STATS["shed_late_max"] = max(STATS["shed_late_max"], sum(len(j["slots"]) for j in late))
    back = {i for j in late for i in j["slots"]}
    return [i for i in order if i not in back] + [i for i in order if i in back]


def edf_reorder(st: _State, sched, now=None, wall_now=None) -> bool:
    """Order plain waiting requests (not started, not blocked) by TTFT deadline = arrival + EDF_FACTOR x predicted
    cold single-run prefill time (the SLO bound is 10x; the factor matters because arrivals differ). With a burst this is
    shortest-document-first; under sustained load an old long document still wins once its deadline is nearest
    (no starvation). Preemptive EDF minimises the maximum lateness on one machine (Horn 1974), i.e. it is the order
    that keeps max TTFT/single smallest. vLLM's cache-aware reorder runs afterwards with ties broken by position,
    so cached follow-ups still go first and cold documents keep this order. Only slots held by plain waiting
    requests are permuted (same rule as vLLM's own reorder)."""
    waiting = sched.waiting
    if len(waiting) < 2:
        return False
    head = list(itertools.islice(waiting, WINDOW))
    slots = [i for i, r in enumerate(head)
             if getattr(r.status, "name", r.status) == "WAITING" and not r.num_computed_tokens]
    if len(slots) < 2:
        return False
    b = sched.max_num_scheduled_tokens
    key = {i: head[i].arrival_time + EDF_FACTOR * REF_PF_RATIO * st.model.prefill_time(0, head[i].num_prompt_tokens, b)
           for i in slots}
    order = sorted(slots, key=lambda i: (key[i], i))
    if EDF_SHED and now is not None and wall_now is not None:
        try:
            order = shed_order(st, sched, head, order, now, wall_now)
        except Exception as e:  # noqa: BLE001  (the EDF order stands)
            if not STATS["shed_errors"]:
                _log(f"shed order error (ignored, EDF order kept): {type(e).__name__}: {e}")
            STATS["shed_errors"] += 1
    if order == slots:
        return False
    new = list(head)
    for slot, src in zip(slots, order):
        new[slot] = head[src]
    waiting.remove_requests(head)
    for r in reversed(new):
        waiting.prepend_request(r)
    STATS["edf_reorders"] += 1
    return True


def _need_blocks(sched, req) -> int:
    """Blocks vLLM's whole-ISL admission test (scheduler_reserve_full_isl) needs for a request with no prefix hit."""
    kvm = sched.kv_cache_manager
    n = min(req.num_tokens, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=0, num_local_computed_tokens=0, num_tokens_main_model=n,
        apply_admission_cap=True, prefill_end=req.num_prompt_tokens) + kvm.watermark_blocks


def _freeable_blocks(sched, rid) -> int:
    """Blocks that return to the free pool when request rid finishes (owned by it alone)."""
    total = 0
    for m in sched.kv_cache_manager.coordinator.single_type_managers:
        total += sum(1 for b in m.req_to_blocks.get(rid, ()) if b.ref_cnt <= 1 and not getattr(b, "is_null", False))
    return total


def _outstanding_blocks(sched, req) -> int:
    """Blocks a running prefilling request still needs to hold its whole prompt."""
    kvm = sched.kv_cache_manager
    n = min(req.num_tokens, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=req.num_computed_tokens,
        num_local_computed_tokens=req.num_computed_tokens, num_tokens_main_model=n, apply_admission_cap=True,
        prefill_end=req.num_prompt_tokens)


def _chunk_blocks(sched, req, x) -> int:
    """Blocks vLLM allocates to advance a running prefill by x tokens."""
    kvm = sched.kv_cache_manager
    n = min(req.num_computed_tokens + x, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=req.num_computed_tokens,
        num_local_computed_tokens=req.num_computed_tokens, num_tokens_main_model=n,
        prefill_end=req.num_prompt_tokens)


def kv_pressure(sched, decodes, prefilling) -> bool:
    """True when the prefill work in front does not fit the free KV pool and a long decode (max_tokens > SHORT_MAX)
    holds blocks alone (finishing it sooner returns them)."""
    long_owner = False
    for r in decodes:
        mt = getattr(getattr(r, "sampling_params", None), "max_tokens", None)
        if (mt is None or mt > SHORT_MAX) and _freeable_blocks(sched, r.request_id) > 0:
            long_owner = True
            break
    if not long_owner:
        return False
    need = sum(_outstanding_blocks(sched, r) for r in prefilling)
    for r in itertools.islice(sched.waiting, WINDOW):
        if expected_hit(sched, r) < r.num_prompt_tokens // 2:     # first cold document in service order
            need += _need_blocks(sched, r)
            break
    return need > sched.kv_cache_manager.block_pool.get_num_free_blocks()


# I-17 sibling reserve (HERMES_SLO_SIB_RESERVE=1). A100 80GB PCIe, 2026-12-10 (w03-v122-l1): when the leader of book
# 32 passed its junction, 3 of its 5 held siblings were admitted and 2 found no free block: the overcommitted prefill
# of the next book takes every block the moment it is freed (running requests are served before waiting ones). The
# two started 90 s later from the host tier (TTFT 18.7x single run; book 48 likewise, 38 s). The prefill pacing and
# the overcommit credit therefore leave the blocks those requests need (suffix pages + state pages) to everyone but
# their own leader, from shortly before the leader reaches the junction until they are admitted, for at most
# SIB_MAX_S per request (so a reserve that cannot be met never holds a prefill for long). Scheduling only.
SIB_RESERVE = os.environ.get("HERMES_SLO_SIB_RESERVE", "0") == "1"
SIB_RESERVE_MAX = int(os.environ.get("HERMES_SLO_SIB_RESERVE_MAX", "32"))    # blocks (pool: ~330)
SIB_REST_MAX = int(os.environ.get("HERMES_SLO_SIB_REST_MAX", "4096"))        # tokens a sibling may still have to compute
SIB_EXTRA = int(os.environ.get("HERMES_SLO_SIB_EXTRA", "2"))                 # state pages per sibling
SIB_NEAR = int(os.environ.get("HERMES_SLO_SIB_NEAR", "16384"))               # leader within this many tokens of the junction
SIB_MAX_S = float(os.environ.get("HERMES_SLO_SIB_MAX_S", "8"))
_SIB_SEEN: dict = {}                    # request_id -> monotonic time the request first counted
_SIB_CACHE: list = [None, (0, {})]     # [(id(scheduler), current_step), result]
SIB_BACKOFF_S = float(os.environ.get("HERMES_SLO_SIB_BACKOFF_S", "2.0"))
_SIB_STEP: dict = {"ids": frozenset(), "fails": 0, "until": 0.0}   # last sibling step's ready set (livelock guard)


def sibling_reserve(sched, now=None):
    """(total, by_owner): blocks to keep free for waiting requests that need at most SIB_REST_MAX tokens beyond a GPU
    prefix hit, or beyond the junction a running prefill (their owner) is about to leave. by_owner[id(owner)] is the
    part that belongs to that prefill's own siblings (never charged to the owner itself)."""
    from hermes.scheduler import prefix_defer
    step = getattr(sched, "current_step", None) if now is None else None
    if step is not None and _SIB_CACHE[0] == (id(sched), step):
        return _SIB_CACHE[1]                   # pacing, credit and the step trace share one evaluation per step
    now = time.monotonic() if now is None else now
    blk = sched.cache_config.block_size
    probe = sched.kv_cache_manager.get_num_cached_tokens
    total, by_owner, seen = 0, {}, set()
    queue = itertools.chain(sched.waiting, getattr(sched, "skipped_waiting", ()) or ())
    for r in itertools.islice(queue, WINDOW):
        if r.num_computed_tokens or getattr(r, "num_preemptions", 0):
            continue
        hit, owner = 0, None
        try:
            hit = probe(r)
        except Exception:  # noqa: BLE001
            hit = 0
        o, j = prefix_defer.find_inflight_owner(sched, r)
        if o is not None and j > hit:
            if j - o.num_computed_tokens > SIB_NEAR:
                continue                       # the leader is far from the junction: nothing to protect yet
            hit, owner = j, o
        rest = r.num_prompt_tokens - hit
        if hit <= 0 or rest > SIB_REST_MAX:
            continue
        rid = r.request_id
        seen.add(rid)
        t0 = _SIB_SEEN.setdefault(rid, now)
        if owner is None and now - t0 > SIB_MAX_S:
            STATS["sib_expired"] += 1
            continue                           # admissible for SIB_MAX_S and still waiting: stop holding blocks for it
        if owner is not None:
            _SIB_SEEN[rid] = now               # the clock starts when the request becomes admissible
        need = -(-rest // blk) + SIB_EXTRA
        if total + need > SIB_RESERVE_MAX:
            break
        total += need
        if owner is not None:
            by_owner[id(owner)] = by_owner.get(id(owner), 0) + need
    for rid in [k for k in _SIB_SEEN if k not in seen]:
        del _SIB_SEEN[rid]
    if step is not None:
        _SIB_CACHE[0], _SIB_CACHE[1] = (id(sched), step), (total, by_owner)
    return total, by_owner


def sibling_step(sched, budget):
    """Token side of the sibling reserve. A waiting request that is ready (GPU prefix hit, at most READY_MAX_TOKENS
    left) gets no tokens while a long prefill runs: running requests are served first and a KV-paced or TPOT-limited
    budget is exactly decodes + that prefill's chunk (w03-v122-l1: 2793 paced steps in a row). When such requests
    wait and their blocks are free, this step serves them instead: long running prefills sit the step out (vLLM's
    per-request step gate, no preemption), prefills about to finish and the decodes run as planned.
    Returns (prefills to skip, budget) or ([], budget) when the step stays as planned."""
    prefilling = [r for r in sched.running if r.num_computed_tokens < r.num_prompt_tokens]
    long_pf = [r for r in prefilling if r.num_prompt_tokens - r.num_computed_tokens > READY_MAX_TOKENS]
    if not long_pf:
        return [], budget                      # nobody takes the budget away from the waiting requests
    ready = ready_remainders(sched)
    if not ready:
        _SIB_STEP["fails"] = 0
        return [], budget
    # livelock guard: vLLM admits in queue order and stops at the first waiting request that does not fit, so a
    # sibling step can admit nothing. Two such steps in a row (same ready set) -> no sibling steps for SIB_BACKOFF_S.
    now = time.monotonic()
    ids = frozenset(r.request_id for r, _ in ready)
    if _SIB_STEP["ids"] and _SIB_STEP["ids"] <= ids:
        _SIB_STEP["fails"] += 1
        if _SIB_STEP["fails"] >= 2:
            _SIB_STEP.update(ids=frozenset(), fails=0, until=now + SIB_BACKOFF_S)
            STATS["sib_backoff"] += 1
    elif _SIB_STEP["ids"]:
        _SIB_STEP["fails"] = 0
    _SIB_STEP["ids"] = frozenset()
    if now < _SIB_STEP["until"]:
        return [], budget
    decodes = [r for r in sched.running if r.num_computed_tokens >= r.num_prompt_tokens]
    room = (budget if budget is not None else sched.max_num_scheduled_tokens) - dec_budget(decodes)
    if room < MIN_PREFILL:
        return [], budget                      # a decode-only step is planned (TPOT allowance, sprint)
    blk = sched.cache_config.block_size
    free = sched.kv_cache_manager.block_pool.get_num_free_blocks() - OC_RESERVE * len(decodes)
    tok = sum(r.num_prompt_tokens - r.num_computed_tokens for r in prefilling if r not in long_pf)
    n = 0
    for _, rem in ready:
        need = -(-rem // blk) + SIB_EXTRA
        if need > free:
            break
        free -= need
        tok += rem + 1
        n += 1
    if n == 0:
        return [], budget
    STATS["sib_steps"] += 1
    STATS["sib_requests"] += n
    _SIB_STEP["ids"] = ids
    return long_pf, dec_budget(decodes) + min(tok, room)


def ready_first_need(sched, ready, decodes, prefilling) -> int:
    """Tokens a ready-first step needs (S7), or 0 when sibling_step would not take the step: no long prefill to sit
    out, sibling steps in back-off, or the first ready request's blocks are not free. Mirrors sibling_step so that the
    small budget is never handed to the long prefill instead (that would be the 500-token steps banking removed)."""
    if not SIB_RESERVE or not ready:
        return 0
    if not any(r.num_prompt_tokens - r.num_computed_tokens > READY_MAX_TOKENS for r in prefilling):
        return 0
    if time.monotonic() < _SIB_STEP["until"]:
        return 0
    blk = sched.cache_config.block_size
    free = sched.kv_cache_manager.block_pool.get_num_free_blocks() - OC_RESERVE * len(decodes)
    tok = sum(r.num_prompt_tokens - r.num_computed_tokens for r in prefilling
              if r.num_prompt_tokens - r.num_computed_tokens <= READY_MAX_TOKENS)
    n = 0
    for _, rem in ready:
        need = -(-rem // blk) + SIB_EXTRA
        if need > free:
            break
        free -= need
        tok += rem + 1
        n += 1
    return tok if n else 0


def overcommit_credit(sched) -> int:
    """Blocks beyond the free pool a new admission may count on (see OVERCOMMIT)."""
    credit = 0
    if SIB_RESERVE:
        try:
            credit -= sibling_reserve(sched)[0]
        except Exception:  # noqa: BLE001
            STATS["sib_errors"] += 1
    for r in sched.running:
        if r.num_computed_tokens >= r.num_prompt_tokens:
            credit += _freeable_blocks(sched, r.request_id)
        else:
            credit -= _outstanding_blocks(sched, r)
        credit -= OC_RESERVE
    return credit


def oc_must_pace(st, decodes, prefilling, now) -> bool:
    """Whether this step's prefill chunks are limited to the blocks free now.

    With a decode running: always (I-13). Without one (I-18, OC_PACE_IDLE): also, because the blocks of a request
    that just finished come back one step late (vLLM defers the free while a step scheduled before the finish is
    still in flight, and a KV connector may delay it further). Stock vLLM answers the failed chunk allocation by
    preempting running[-1], which with no decode left is the prefill itself: A100 80GB PCIe 2026-12-10
    (w03-v122-l1, +234.96 s) a 208,473-token prompt lost 147 blocks = 160K computed tokens this way, 94% of the
    run's recomputation. A prefill that cannot advance at all waits at most OC_IDLE_WAIT_S (empty steps), then the
    step is left to stock vLLM so a real deadlock (prefills holding the whole pool) is still resolved."""
    if not prefilling:
        return False
    if decodes:
        st.oc_idle_t0 = None
        return True
    if not OC_PACE_IDLE:
        return False
    if st.oc_idle_t0 is not None and now - st.oc_idle_t0 > OC_IDLE_WAIT_S:
        STATS["oc_idle_fallback"] += 1
        st.oc_idle_t0 = None
        return False
    return True


def pace_prefill(sched, budget, decodes, prefilling) -> int:
    """Largest token budget whose prefill chunks fit the blocks free now. Prefilling requests are served in running
    order; the first one that does not fit gets the largest chunk that does, and nothing after it is planned (vLLM
    would otherwise preempt to make room)."""
    kvm = sched.kv_cache_manager
    avail = kvm.block_pool.get_num_free_blocks() - OC_RESERVE * len(decodes)
    res_total, res_owner = 0, {}
    if SIB_RESERVE:
        try:
            res_total, res_owner = sibling_reserve(sched)
        except Exception as e:  # noqa: BLE001
            if not STATS["sib_errors"]:
                _log(f"sibling reserve error (ignored): {type(e).__name__}: {e}")
            STATS["sib_errors"] += 1
    left = budget - dec_budget(decodes)
    total = 0
    for r in prefilling:
        if left <= 0:
            break
        x = min(left, r.num_prompt_tokens - r.num_computed_tokens)
        need = _chunk_blocks(sched, r, x)
        res = res_total - res_owner.get(id(r), 0)       # a leader is never charged for its own siblings
        if need > avail - res:
            if res > 0 and need <= avail:
                STATS["sib_reserved_steps"] += 1
            lim = avail - res
            lo, hi = 0, x
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _chunk_blocks(sched, r, mid) <= lim:
                    lo = mid
                else:
                    hi = mid - 1
            return dec_budget(decodes) + total + lo
        avail -= need
        total += x
        left -= x
    return budget


def install_overcommit(kvm, sched) -> None:
    """Wrap this scheduler's allocate_slots: a whole-ISL admission that fails on the free pool alone is retried with
    the overcommit credit added to the free count for that one check (the chunk allocation itself stays exact)."""
    orig = kvm.allocate_slots
    pool = kvm.block_pool

    def allocate_slots(request, *args, **kwargs):
        out = orig(request, *args, **kwargs)
        if out is not None or not kwargs.get("full_sequence_must_fit"):
            return out
        try:
            credit = overcommit_credit(sched)
        except Exception as e:  # noqa: BLE001
            if not STATS["oc_errors"]:
                _log(f"overcommit credit error (admission unchanged): {type(e).__name__}: {e}")
            STATS["oc_errors"] += 1
            return out
        if credit <= 0:
            return out
        real = pool.get_num_free_blocks
        calls = [0]

        def boosted():
            calls[0] += 1
            return real() + credit if calls[0] == 1 else real()   # 1st call = the whole-ISL check only
        pool.get_num_free_blocks = boosted
        try:
            out = orig(request, *args, **kwargs)
        finally:
            del pool.get_num_free_blocks
        if out is not None:
            STATS["oc_admits"] += 1
        return out

    kvm.allocate_slots = allocate_slots


def easy_backfill(st: _State, sched, now) -> int:
    """EASY backfilling (Lifka 1995; Mu'alem & Feitelson 2001) in front of vLLM's head-of-line admission break.

    vLLM admits waiting requests in queue order and stops at the first one whose whole prompt does not fit
    (scheduler.py: `if new_blocks is None: break`). With EDF the head is often a long cold document waiting for a
    decoding summary to free memory; everything behind it waits too. EASY gives the head a reservation R = the
    predicted time enough blocks free up (decoding requests finish, upper bound: max_tokens), and moves a later
    plain waiting request c ahead of it only if c fits now and its predicted service (prefill + max_tokens decode
    steps) ends before R, so the head's start is not delayed by c's memory. The exact fit test stays vLLM's own: a
    moved request that does not fit hits the same break, as before. Pure ordering; returns the number moved."""
    waiting = sched.waiting
    if len(waiting) < 2 or not sched.running:
        return 0
    head = list(itertools.islice(waiting, WINDOW))
    plain = [i for i, r in enumerate(head)
             if getattr(r.status, "name", r.status) == "WAITING" and not r.num_computed_tokens]
    if len(plain) < 2:
        return 0
    h = head[plain[0]]
    kvm = sched.kv_cache_manager
    free = kvm.block_pool.get_num_free_blocks()
    if expected_hit(sched, h) > 0:
        return 0                                   # a cached head is cheap; vLLM's cache-aware order handles it
    deficit = _need_blocks(sched, h) - free
    if deficit <= 0:
        return 0
    model = st.model
    decodes = [r for r in sched.running if r.num_computed_tokens >= r.num_prompt_tokens]
    c_mtok = sum(r.num_computed_tokens for r in decodes) / 1e6
    step = model.predict_decode(max(len(decodes), 1), c_mtok)
    t0 = st.inflight_end(now)
    finish = sorted(((r.max_tokens - r.num_output_tokens) * step, _freeable_blocks(sched, r.request_id))
                    for r in decodes)
    R, got = math.inf, 0
    for t, blocks in finish:
        got += blocks
        if got >= deficit:
            R = t0 + t
            break
    if R == math.inf:
        return 0                                   # no prediction of when the head fits: keep FIFO/EDF order
    budget = sched.max_num_scheduled_tokens
    moved = []
    for i in plain[1:]:
        c = head[i]
        hit = expected_hit(sched, c)
        service = model.prefill_time(hit, c.num_prompt_tokens - hit, budget) + c.max_tokens * step
        if t0 + service < R:
            moved.append(i)
            if len(moved) >= BACKFILL_MAX:
                break
    if not moved:
        return 0
    # new order of the plain slots: moved candidates first (keeping their order), then the head and the rest
    order = moved + [i for i in plain if i not in moved]
    new = list(head)
    for slot, src in zip(plain, order):
        new[slot] = head[src]
    waiting.remove_requests(head)
    for r in reversed(new):
        waiting.prepend_request(r)
    STATS["backfill_steps"] += 1
    STATS["backfilled"] += len(moved)
    if TRACE:
        _log(f"backfill head={h.request_id[:12]} deficit={deficit} R={R - now:.2f}s moved={len(moved)}")
    return len(moved)


def decode_allowance(st: _State, r, now, t_start, model):
    """(a_i, tau, n, first) of one decoding request for the step that starts at t_start; None before its first token.
    a_i = tau * (counted intervals) - elapsed since its first token: the time the next step may still take."""
    # tokens that will exist when this step starts (observed + produced by steps still in flight)
    n = r.num_output_tokens + st.inflight_tokens(r.request_id)
    if n < 1:
        return None
    # first token not observed yet (async scheduling: it is produced by an in-flight step) -> it arrives at
    # t_start at the latest; using t_start is exact for that worst case.
    f = st.first.get(r.request_id)
    if f is None:
        if r.num_output_tokens > 0:
            # an observed token without a recorded first-token time (k8-official 2026-12-08: short answers got
            # 0.4-0.9 s steps, the allowance growing as tau*(n-1) with no elapsed time charged): record it now
            f = st.first[r.request_id] = now
            STATS["first_fallback"] += 1
        else:
            f = t_start
    c_mtok = r.num_computed_tokens / 1e6
    if REF_ABS and REF_DEC0 > 0:
        tau = st.kappa * min(REF_DEC0 + REF_DEC_CTX * c_mtok, DEC_CAP_S)
    else:
        tau = st.kappa * ref_ratio(c_mtok) * min(model.decode_ref(c_mtok), DEC_CAP_S)
    # The client divides by (text tokens - 1) and the final EOS step carries no text, so the token this step
    # produces may be EOS: worst case is n-1 counted intervals spanning n steps (n >= 2); for n == 1 the
    # client's TPOT exists only if this token is text (1 interval).
    return tau * max(n - 1, 1) - (t_start - f), tau, n, f


def plan_step(st: _State, sched, now, wall_now):
    """Return (token_budget or None for 'unchanged', long_prefill_cap or 0) and reorder sched.running in place."""
    running = sched.running
    decodes = [r for r in running if r.num_computed_tokens >= r.num_prompt_tokens]
    prefilling = [r for r in running if r.num_computed_tokens < r.num_prompt_tokens]
    if prefilling:
        prefilling.sort(key=lambda r: r.num_prompt_tokens - r.num_computed_tokens)
        if VICTIM_MIN_DEBT and len(prefilling) > 1:
            # recompute debt: vLLM's victim on a failed allocation is running[-1]. Keep the prefill that has computed
            # the least there (it is also served last), not the one with the most tokens left: a 208K-token prompt
            # 100K into its prefill must not be the victim while a prompt that has just started is running.
            v = min(prefilling, key=lambda r: r.num_computed_tokens)
            if v is not prefilling[-1]:
                prefilling.remove(v)
                prefilling.append(v)
                STATS["victim_reordered"] += 1
        running[:] = decodes + prefilling
    budget0 = sched.max_num_scheduled_tokens
    model = st.model
    t_start = st.inflight_end(now)

    ready = ready_remainders(sched) if sched.waiting else []

    # TTFT pressure -> kappa (projection of queued prefill work in service order)
    kappa_prev = st.kappa
    st.kappa = KAPPA
    if KAPPA_MAX > KAPPA and (prefilling or sched.waiting):
        t, worst = t_start - now, 0.0
        queue = [(r, r.num_computed_tokens) for r in prefilling]
        queue += [(r, expected_hit(sched, r)) for r in itertools.islice(sched.waiting, WINDOW)]
        stretch = 1.0
        if KAPPA_PARITY and PARITY_DUTY and any(
                getattr(getattr(r, "sampling_params", None), "max_tokens", None) is None
                or r.sampling_params.max_tokens > SHORT_MAX for r in decodes):
            # a long decode shares every tau with the prefill: the queue advances at the duty cycle of the kappa in
            # force (previous step's value; bounded so a floor near 1/REF_STEP_RATIO cannot blow the projection up)
            stretch = 1.0 / max(1.0 - 1.0 / max(kappa_prev * ref_ratio(0.1), 1.01), 0.25)
        for r, start in queue:
            t += stretch * model.prefill_time(start, r.num_prompt_tokens - start, budget0)
            single = REF_PF_RATIO * model.prefill_time(0, r.num_prompt_tokens, budget0)
            if single > 0:
                worst = max(worst, (wall_now - r.arrival_time + t) / single)
        if KAPPA_PARITY:
            st.kappa = min(max(PARITY_GAIN * worst, KAPPA), KAPPA_MAX)
            if st.kappa > KAPPA:
                STATS["parity_steps"] += 1
        else:
            p = worst / TTFT_TARGET
            st.kappa = KAPPA + (KAPPA_MAX - KAPPA) * min(max(2.0 * (p - 0.5), 0.0), 1.0)
        if KAPPA_EMERG > KAPPA_MAX and worst > KAPPA_MAX:
            st.kappa = max(st.kappa, min(worst, KAPPA_EMERG))
            STATS["kappa_emerg_steps"] += 1

    if KAPPA_KV > 0 and decodes and st.kappa > KAPPA_KV and (prefilling or sched.waiting):
        try:
            if kv_pressure(sched, decodes, prefilling):
                st.kappa = KAPPA_KV
                STATS["kv_pressure_steps"] += 1
        except Exception as e:  # noqa: BLE001
            if not STATS["kvp_errors"]:
                _log(f"kv pressure check error (ignored): {type(e).__name__}: {e}")
            STATS["kvp_errors"] += 1

    if SPRINT_N > 0 and decodes:
        sprint = []
        for r in decodes:
            sp = getattr(r, "sampling_params", None)
            mt = getattr(sp, "max_tokens", None)
            if mt is None or mt > SHORT_MAX:
                continue
            n = r.num_output_tokens + st.inflight_tokens(r.request_id)
            if n < 1 or n >= SPRINT_N:
                continue
            f = st.first.get(r.request_id)
            if f is not None and now - f > SPRINT_T:
                continue
            sprint.append(r)
        if sprint and SPRINT_GUARD and len(sprint) < len(decodes):
            ids = {id(r) for r in sprint}
            t_sp = model.predict_decode(len(sprint), sum(r.num_computed_tokens for r in sprint) / 1e6)
            if SPRINT_GUARD_NEXT:
                # a decode left out of this step gets its next token from the step AFTER it: the allowance has to
                # cover both (ctrl_sim 2026-12-10: without it the paused decode's first interval ends up to one
                # decode step late, 1.08-1.36x the bound at token 2)
                t_sp += model.predict_decode(len(decodes), sum(r.num_computed_tokens for r in decodes) / 1e6)
            others = (decode_allowance(st, r, now, t_start, model) for r in decodes if id(r) not in ids)
            worst = min((da[0] for da in others if da is not None), default=math.inf)
            if worst * SAFETY - MARGIN_S < t_sp:
                running[:] = decodes + prefilling
                STATS["sprint_shared_steps"] += 1
                if TRACE:
                    _log(f"plan t={now:.3f} sprint shared n_dec={len(decodes)} worst_allow={worst:.3f}")
                return dec_budget(decodes), 0
        if sprint:
            ids = {id(r) for r in sprint}
            running[:] = sprint + [r for r in running if id(r) not in ids]
            STATS["sprint_steps"] += 1
            if TRACE:
                _log(f"plan t={now:.3f} sprint n={len(sprint)}")
            return dec_budget(sprint), 0

    # per-request mean-TPOT allowance
    allow = math.inf
    tau_min = math.inf
    c_mtok = sum(r.num_computed_tokens for r in decodes) / 1e6
    for r in decodes:
        da = decode_allowance(st, r, now, t_start, model)
        if da is None:
            continue
        a_i, tau, n, f = da
        tau_min = min(tau_min, tau)
        if TRACE and a_i < allow:
            st.trace_bind = (r.request_id[:12], n, round(t_start - f, 3), round(tau, 3))
        allow = min(allow, a_i)
    if UNIFORM and tau_min < math.inf:
        allow = min(allow, tau_min)
    starts = [r.num_computed_tokens for r in prefilling] + [r.num_prompt_tokens - rem for r, rem in ready]
    if not starts and sched.waiting:
        starts = [0]
    start = max(starts) if starts else 0
    cap = budget0 - dec_budget(decodes)
    if T_MAX_S > 0 and cap > 0:
        # step-length cap: lowers the largest chunk any step may carry (the banking target below follows it)
        t_cap = max(model.max_prefill(T_MAX_S, len(decodes), c_mtok, start, cap), min(T_MAX_FLOOR, cap))
        if t_cap < cap:
            cap = t_cap
            STATS["tmax_capped_steps"] += 1
    if allow == math.inf:
        if cap < budget0 - dec_budget(decodes):
            return dec_budget(decodes) + cap, 0   # no decode is running: only the step cap applies
        return None, 0
    allow = allow * SAFETY - MARGIN_S
    p_allow = model.max_prefill(allow, len(decodes), c_mtok, start, cap) if cap > 0 else 0
    if p_allow < MIN_PREFILL:
        p_allow = 0
    if BANK:
        if 0 < p_allow < cap:
            # I-19: a prefill step pays a fixed cost whatever its size (see BANK above), a decode-only step is ~3x
            # cheaper. Take the step only when the allowance covers the whole chunk that could be scheduled;
            # otherwise decode only: every request's allowance grows by tau - step, the mean-TPOT invariant is the
            # same formula as before.
            pending = sum(r.num_prompt_tokens - r.num_computed_tokens for r in prefilling) \
                + sum(rem + 1 for _, rem in ready)
            if pending == 0 and sched.waiting:
                pending = cap                      # a waiting request may start in this step: size unknown here
            want = min(cap, pending)
            ready_need = ready_first_need(sched, ready, decodes, prefilling) if (READY_FIRST and ready) else 0
            if 0 < ready_need <= p_allow:
                # S7: the allowance covers the waiting requests whose prefix is on the GPU: serve them in this step
                # (sibling_step lets the long prefills sit it out); banking for the full chunk goes on afterwards
                p_allow = max(ready_need, MIN_PREFILL)
                STATS["ready_first_steps"] += 1
            elif p_allow < BANK_FRAC * want and st.bank_run < BANK_MAX:
                st.bank_run += 1
                STATS["bank_steps"] += 1
                p_allow = 0
            else:
                st.bank_run = 0
                STATS["bank_spend_steps"] += 1
        elif p_allow >= cap:
            st.bank_run = 0
    STATS["steps_controlled"] += 1
    if p_allow == 0:
        STATS["decode_only_steps"] += 1
    elif p_allow < cap:
        STATS["prefill_limited_steps"] += 1
    budget = dec_budget(decodes) + p_allow
    if TRACE:
        _log(f"plan t={now:.3f} inflight_end={t_start:.3f} allow={allow:.3f} kappa={st.kappa:.2f} n_dec={len(decodes)} "
             f"start={start} p_allow={p_allow} bind={getattr(st, 'trace_bind', None)}")
        st.trace_bind = None
    if budget <= 0:
        return None, 0
    long_cap = 0
    if ready and prefilling and p_allow > 0:
        reserve = sum(rem + 1 for _, rem in ready)
        long_cap = max(p_allow - reserve, MIN_PREFILL)
    return min(budget, budget0), long_cap


def install() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_hermes_slo", False):
        return
    orig_schedule = Scheduler.schedule
    orig_update = Scheduler.update_from_output

    def state(self) -> _State:
        st = getattr(self, "_hermes_slo_state", None)
        if st is None:
            st = self._hermes_slo_state = _State()
        return st

    def schedule(self, *args, **kwargs):
        st = state(self)
        now = time.monotonic()
        _DEC_TOK[0] = 1 + int(getattr(self, "num_spec_tokens", 0) or 0)
        settle = False
        if SETTLE_QUIET_S > 0 and not st.failed:
            try:
                settle_note(st, self, now)
                settle = settle_hold(st, self, now)
                settle_episode(st, self, now, settle)
            except Exception as e:  # noqa: BLE001
                settle = False
                if not STATS["settle_errors"]:
                    _log(f"settle check error (ignored): {type(e).__name__}: {e}")
                STATS["settle_errors"] += 1
            if settle:
                STATS["settle_steps"] += 1
        if (DEFER_S > 0 or settle) and not st.failed:
            try:
                defer = settle or defer_next_step(st, now)
            except Exception as e:  # noqa: BLE001
                defer = False
                if not STATS["defer_errors"]:
                    _log(f"defer check error (ignored): {type(e).__name__}: {e}")
                STATS["defer_errors"] += 1
            if defer:
                # empty step: nothing is planned on stale information; the engine waits for the step in flight
                old_budget = self.max_num_scheduled_tokens
                try:
                    self.max_num_scheduled_tokens = 0
                    out = orig_schedule(self, *args, **kwargs)
                finally:
                    self.max_num_scheduled_tokens = old_budget
                STATS["defer_steps"] += 1
                try:
                    if out.total_num_scheduled_tokens:
                        # cannot happen with a zero budget; if it does, account for the step like any other
                        n_pf, attn_g, n_dec, c_mtok, emit = step_shape(self, out)
                        st.pending.append((out, now, (n_pf, attn_g, n_dec, c_mtok),
                                           st.model.predict(n_pf, attn_g, n_dec, c_mtok), emit))
                        STATS["defer_nonempty"] += 1
                    else:
                        st.pending.append((out, now, (0, 0.0, 0, 0.0), 0.0, ()))
                except Exception as e:  # noqa: BLE001
                    st.failed = True
                    _log(f"shape error, controller disabled: {type(e).__name__}: {e}")
                return out
        budget, long_cap = None, 0
        if EDF and not st.failed:
            try:
                edf_reorder(st, self, now, time.time())
            except Exception as e:  # noqa: BLE001
                _log(f"edf reorder error (ignored): {type(e).__name__}: {e}")
        if BACKFILL and not st.failed:
            try:
                easy_backfill(st, self, now)
            except Exception as e:  # noqa: BLE001
                if not STATS["backfill_errors"]:
                    _log(f"backfill error (ignored): {type(e).__name__}: {e}")
                STATS["backfill_errors"] += 1
        if not st.failed and self.scheduler_config.enable_chunked_prefill and self.running:
            try:
                budget, long_cap = plan_step(st, self, now, time.time())
            except Exception as e:  # never let the controller take the engine down
                st.failed = True
                _log(f"controller error, falling back to stock scheduling: {type(e).__name__}: {e}")
                budget, long_cap = None, 0
        sib_skip = []
        if SIB_RESERVE and not st.failed and self.waiting and self.running:
            try:
                sib_skip, budget = sibling_step(self, budget)
                if sib_skip:
                    long_cap = 0
            except Exception as e:  # noqa: BLE001
                sib_skip = []
                if not STATS["sib_errors"]:
                    _log(f"sibling step error (ignored): {type(e).__name__}: {e}")
                STATS["sib_errors"] += 1
        if OVERCOMMIT and not st.failed:
            try:
                if not getattr(self, "_hermes_oc", False):
                    install_overcommit(self.kv_cache_manager, self)
                    self._hermes_oc = True
                decodes = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
                prefilling = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
                if oc_must_pace(st, decodes, prefilling, now) and budget != dec_budget(decodes) and not sib_skip:
                    b = budget if budget is not None else self.max_num_scheduled_tokens
                    paced = pace_prefill(self, b, decodes, prefilling)
                    if paced < b:
                        budget = paced
                        long_cap = 0
                        STATS["oc_paced"] += 1
                        if not decodes:
                            STATS["oc_paced_nodecode"] += 1
                            if paced <= 0:
                                # nothing fits: an empty step lets the in-flight step finish and its deferred block
                                # frees drain; bounded by OC_IDLE_WAIT_S (oc_must_pace)
                                STATS["oc_idle_wait_steps"] += 1
                                if st.oc_idle_t0 is None:
                                    st.oc_idle_t0 = now
                            else:
                                st.oc_idle_t0 = None
                    elif not decodes:
                        st.oc_idle_t0 = None
            except Exception as e:  # noqa: BLE001
                if not STATS["oc_errors"]:
                    _log(f"overcommit pacing error (ignored): {type(e).__name__}: {e}")
                STATS["oc_errors"] += 1
        cfg = self.scheduler_config
        old_budget, old_cap = self.max_num_scheduled_tokens, cfg.long_prefill_token_threshold
        try:
            if budget is not None:
                self.max_num_scheduled_tokens = budget
            if long_cap and not (0 < old_cap <= long_cap):
                cfg.long_prefill_token_threshold = long_cap
            for r in sib_skip:
                # schedule() increments current_step first and skips a running request while
                # current_step < next_decode_eligible_step: the request sits out exactly this step
                r.next_decode_eligible_step = self.current_step + 2
            out = orig_schedule(self, *args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = old_budget
            cfg.long_prefill_token_threshold = old_cap
            for r in sib_skip:
                r.next_decode_eligible_step = 0
        if not st.failed:
            try:
                n_pf, attn_g, n_dec, c_mtok, emit = step_shape(self, out)
                pred = st.model.predict(n_pf, attn_g, n_dec, c_mtok) if (n_pf or n_dec) else 0.0
                st.pending.append((out, now, (n_pf, attn_g, n_dec, c_mtok), pred, emit))
            except Exception as e:
                st.failed = True
                _log(f"shape error, controller disabled: {type(e).__name__}: {e}")
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        res = orig_update(self, scheduler_output, model_runner_output)
        st = getattr(self, "_hermes_slo_state", None)
        if st is None or st.failed:
            return res
        try:
            now = time.monotonic()
            entry = None
            for i, p in enumerate(st.pending):
                if p[0] is scheduler_output:
                    entry = p
                    del st.pending[i]
                    break
            if entry is not None:
                _, t_sched, shape, pred, emit = entry
                if shape[0] or shape[2]:
                    dt = now - max(t_sched, st.last_update)
                    if TRACE:
                        _log(f"step done t={now:.3f} n_pf={shape[0]} attn={shape[1]:.3f} n_dec={shape[2]} "
                             f"pred={pred:.3f} actual={dt:.3f}")
                    st.model.observe(*shape, dt)
                for rid in emit:
                    if rid not in st.first:
                        r = self.requests.get(rid)
                        if r is not None and r.num_output_tokens > 0:
                            st.first[rid] = now
            st.last_update = now
            if len(st.first) > 4 * max(len(self.requests), 16):
                st.first = {k: v for k, v in st.first.items() if k in self.requests}
            STATS["updates"] += 1
            if STATS["updates"] % LOG_EVERY == 0:
                _log(f"kappa={st.kappa:.2f} stats={dict(STATS)} model={st.model.summary()}")
        except Exception as e:
            st.failed = True
            _log(f"update error, controller disabled: {type(e).__name__}: {e}")
        return res

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    Scheduler._hermes_slo = True
    _log(f"installed (kappa={KAPPA}, kappa_max={KAPPA_MAX}, kappa_emerg={KAPPA_EMERG}, ttft_target={TTFT_TARGET}, safety={SAFETY}, "
         f"min_prefill={MIN_PREFILL}, ready_max_tokens={READY_MAX_TOKENS}, t_max={T_MAX_S}, backfill={BACKFILL}, "
         f"uniform={UNIFORM}, sprint={SPRINT_N}/{SPRINT_T}s/short<={SHORT_MAX}, sprint_guard={SPRINT_GUARD}, overcommit={OVERCOMMIT}, "
         f"sib_reserve={SIB_RESERVE}, oc_pace_idle={OC_PACE_IDLE}, bank={BANK}/{BANK_FRAC}/{BANK_MAX}, "
         f"ref_step_ratio={REF_STEP_RATIO}, ready_first={READY_FIRST}, edf_factor={EDF_FACTOR}, "
         f"kappa_parity={KAPPA_PARITY}, parity_gain={PARITY_GAIN}, parity_duty={PARITY_DUTY}, defer={DEFER_S}, "
         f"dec_ref_q={DEC_REF_Q}, sprint_guard_next={SPRINT_GUARD_NEXT}, edf_shed={EDF_SHED}, "
         f"shed_factor={SHED_FACTOR}, shed_max_wait={SHED_MAX_WAIT_S}, shed_slack={SHED_SLACK}, ref_dec0={REF_DEC0}, ref_dec_ctx={REF_DEC_CTX}, "
         f"own_cal0={OWN_CAL0}, own_cal_ctx={OWN_CAL_CTX}, ref_pf_ratio={REF_PF_RATIO}, ref_abs={REF_ABS}, "
         f"settle_quiet={SETTLE_QUIET_S}, settle_max={SETTLE_MAX_S}, settle_min_tokens={SETTLE_MIN_TOKENS})")
