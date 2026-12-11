#!/usr/bin/env python3
"""Decision trace of the SLO controller (hermes.scheduler.slo_controller + prefix_defer) [MODEL, CPU only].

The safety net for any refactor of the controller: `benchmarks/sim/ctrl_sim.py` drives the REAL controller code
(installed on a model of vLLM's scheduler exactly as the plugin installs it) with the PRODUCTION option set
(configs/production/submission.yaml) through a fixed set of scenarios and seeds, and every call of the stock
`schedule()` underneath the wrappers is recorded:

  t     simulated time of the call (repr of the float: exact)
  b     token budget the controller left in force (max_num_scheduled_tokens; 0 = an empty step: S14 hold / S9 defer)
  lc    long-prefill cap in force (omitted when 0)
  k     kappa after the plan (omitted while unchanged)
  why   S14 settle decision of this call (omitted while unchanged)
  run   running order after the plan, as request numbers (omitted while unchanged)
  wait  waiting order after EDF / S11 (omitted while unchanged)
  gate  running requests that sit this step out (sibling step)
  p     what was scheduled, in scheduling order: [request, first token, tokens]
Every CHECKPOINT calls and at the end: the controller's counters, prefix_defer's counters and the step-time model's
coefficients. At the end: the controller's log lines (S14 settle episodes, holds, pins) and, per request, first-token
and completion time, output tokens and preemptions.

Production option set, checked on every run (`option_parity`): the controller and prefix_defer options the simulator
installs must equal, name by name and type by type, the module constants a FRESH import of both modules produces under
the environment the launcher hands to vLLM for configs/production/submission.yaml (child process). The scheduler
parameters come from the same config: max_num_seqs (vLLM's max_num_running_reqs), num_speculative_tokens (the
controller budgets 1 + k tokens per decode row from the scheduler's `num_spec_tokens`), and max_num_batched_tokens /
max_model_len, which must equal the simulator's CHUNK / MAX_LEN. Three cases run with k = 0 to keep the
non-speculative budget path under the net (marked `_k0`).

What the simulator does NOT reproduce (so neither do these traces): the n-gram proposer (no request ever gets a draft
token: the production budget path with k = 1 runs, but every decode row is scheduled 1 token, as when prompt lookup
finds no match), vLLM's padding of decode-only steps to 1 + k rows, the page size (BLOCK = 1088 assumed), the real
KV manager and host tier (FakeKVM), GPU step times (TrueCost), and the frontend (tokenization model).

A trace is a property of the controller code AND of the simulator, the workload files under results/workload_analysis
and numpy's least-squares routine. The fixtures were generated from the golden commit; `--root DIR` drives the
sources of another checkout (e.g. `git worktree add DIR golden/v1.3.5`) so that two trees can be compared in any
Python environment:

  python tests/characterization/decision_trace.py --check                      this tree against the fixtures
  python tests/characterization/decision_trace.py --write                      rewrite the fixtures (golden only)
  python tests/characterization/decision_trace.py --root DIR --fixtures OUT --write   traces of another checkout
  python tests/characterization/decision_trace.py --coverage                   controller lines the cases execute
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import lzma
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = HERE / "fixtures" / "decision_trace"
PRODUCTION = "configs/production/submission.yaml"
CHECKPOINT = 250

# (case, ctrl_sim scenario, seed, GPU speed factor, num_spec_tokens: None = the production config's).
# Scenario shapes: benchmarks/sim/ctrl_sim.py.
CASES = [
    # burst with prefix reuse (T2 = the 60 public-sample requests at t = 0): EDF, S11, S14 hold, banking, siblings
    ("burst_reuse_s0", "T2", 0, 1.0, None), ("burst_reuse_s1", "T2", 1, 1.0, None),
    ("burst_reuse_s2", "T2", 2, 1.0, None),
    ("burst_reuse_slow_gpu_s0", "T2", 0, 1.3, None),      # every GPU cost x 1.3: the step model has to follow
    # no prefix reuse, above capacity (the shape closest to the official score): overload order, kappa at the ceiling
    ("no_reuse_r0.05_s0", "T8", 0, 1.0, None), ("no_reuse_r0.05_s1", "T8", 1, 1.0, None),
    ("no_reuse_overload_r0.07_s0", "PN@0.07", 0, 1.0, None), ("no_reuse_overload_r0.07_s1", "PN@0.07", 1, 1.0, None),
    # mixed: the public sample at its own rate, sample-like Poisson, Poisson + bursts, round-robin over the books
    ("public_sample_s0", "T1", 0, 1.0, None), ("mixed_poisson_r0.2_s0", "P@0.2", 0, 1.0, None),
    ("mixed_bursts_s0", "T6", 0, 1.0, None), ("mixed_bursts_s1", "T6", 1, 1.0, None),
    ("interleaved_r0.1_s0", "ILV@0.1", 0, 1.0, None),
    # short answers next to long decodes: sprint, sprint guard, ready-first
    ("short_answers_s0", "T5", 0, 1.0, None), ("short_answers_s1", "T5", 1, 1.0, None),
    ("short_answers_s2", "T5", 2, 1.0, None),
    ("high_reuse_r0.3_s0", "T9", 0, 1.0, None),
    # prefix families in flight / cache pressure: S3 holds, junction pins, sibling reserve, host-tier restores
    ("staggered_siblings_s0", "T3", 0, 1.0, None), ("warm_suffix_s0", "T4", 0, 1.0, None),
    ("cache_pressure_s0", "T7", 0, 1.0, None),
    # the non-speculative decode budget (1 token per decode row): not production, kept under the net
    ("burst_reuse_s0_k0", "T2", 0, 1.0, 0), ("no_reuse_r0.05_s0_k0", "T8", 0, 1.0, 0),
    ("short_answers_s0_k0", "T5", 0, 1.0, 0),
]
# S14 settle episodes are in most of the above (an idle engine meets waiting work at the start of every case and
# after every idle gap); `settle` in the index counts the hold steps and episodes of each case.


def _load(root: Path):
    for p in (str(root / "src"), str(root / "benchmarks" / "sim")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    import ctrl_sim
    if Path(ctrl_sim.__file__).resolve().parents[2] != root.resolve():
        raise RuntimeError(f"ctrl_sim was already imported from {ctrl_sim.__file__}, not from {root}")
    return ctrl_sim


def _f(x) -> str | None:
    return None if x is None else repr(float(x))


def production_scheduler(cs, root: Path) -> dict:
    """Scheduler parameters of the production config as vLLM 0.34 derives them (Scheduler.__init__)."""
    sys.path.insert(0, str(root / "src"))
    from hermes.server import launch
    va = launch.load_config(root / PRODUCTION)["vllm_args"]
    if (va["max_num_batched_tokens"], va["max_model_len"]) != (cs.CHUNK, cs.MAX_LEN):
        raise RuntimeError(f"the simulator's CHUNK / MAX_LEN ({cs.CHUNK}, {cs.MAX_LEN}) are not the production "
                           f"config's ({va['max_num_batched_tokens']}, {va['max_model_len']})")
    if va.get("long_prefill_token_threshold"):
        raise RuntimeError("production sets long_prefill_token_threshold: the simulator's stock config has 0")
    spec = va.get("speculative_config") or {}
    return {"max_num_running_reqs": int(va["max_num_seqs"]),
            "num_spec_tokens": int(spec.get("num_speculative_tokens", 0) or 0)}


def _recording_scheduler(cs, uid: dict, lines: list, sched_params: dict):
    slo = cs.slo
    pd = cs.prefix_defer

    def checkpoint(sched):
        st = getattr(sched, "_hermes_slo_state", None)
        rec = {"ck": len(lines), "stats": dict(sorted(slo.STATS.items())),
               "pd": {k: v for k, v in sorted(pd.STATS.items()) if v}}
        if st is not None:
            m = st.model
            rec["model"] = {"dec": [_f(v) for v in m.dec], "mix": [_f(v) for v in m.mix], "dec_scale": _f(m.dec_scale),
                            "failed": bool(st.failed), "bank_run": st.bank_run, "oc_idle_t0": _f(st.oc_idle_t0)}
        return rec

    class RecordingStock(cs.StockScheduler):
        """The stock scheduler as the wrappers see it; schedule() is the call UNDER every HERMES wrapper."""
        _prev: dict
        _calls = 0

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            for name, val in sched_params.items():
                setattr(self, name, val)

        def schedule(self):
            prev = self.__dict__.setdefault("_prev", {})
            st = getattr(self, "_hermes_slo_state", None)
            rec = {"t": _f(self.clock.t), "b": self.max_num_scheduled_tokens}
            lc = self.scheduler_config.long_prefill_token_threshold
            if lc:
                rec["lc"] = lc
            cur = {"run": [uid[r.request_id] for r in self.running], "wait": [uid[r.request_id] for r in self.waiting]}
            if st is not None:
                cur["k"] = _f(st.kappa)
                cur["why"] = st.settle_why
            for key, val in cur.items():
                if prev.get(key) != val:
                    rec[key] = prev[key] = val
            gate = [uid[r.request_id] for r in self.running if r.next_decode_eligible_step > self.current_step + 1]
            if gate:
                rec["gate"] = gate
            out = super().schedule()
            rec["p"] = [[uid[r.request_id], c, n] for r, c, n in out.plan]
            lines.append(rec)
            self._calls += 1
            if self._calls % CHECKPOINT == 0:
                lines.append(checkpoint(self))
            return out

    RecordingStock.checkpoint = staticmethod(checkpoint)
    return RecordingStock


def trace(cs, root: Path, scenario: str, seed: int, speed: float, spec: int | None = None) -> tuple[str, dict]:
    """(trace text, summary) of one case."""
    policy = cs.policy_from_config(root / PRODUCTION)
    sched_params = production_scheduler(cs, root)
    if spec is not None:
        sched_params["num_spec_tokens"] = spec
    base = cs.TrueCost()
    cost = dataclasses.replace(base, **{f: getattr(base, f) * speed
                                        for f in ("dec0", "dec_row", "dec_ctx", "pf_fixed", "pf_ctx", "pf_tok",
                                                  "pf_attn")})
    specs = cs.build_scenario(scenario, seed, cost=cost)
    uid = {s.rid: i for i, s in enumerate(specs)}
    lines: list = []
    stock = cs.StockScheduler
    cs.StockScheduler = rec_cls = _recording_scheduler(cs, uid, lines, sched_params)
    try:
        sim = cs.Sim(specs, policy, cost=cost, seed=seed, scenario=scenario, policy_name="production")
        sim.run()
    finally:
        cs.StockScheduler = stock
    head = {"scenario": scenario, "seed": seed, "gpu_speed_factor": speed, "policy": policy, "scheduler": sched_params,
            "requests": [[s.rid, s.prompt, s.shared, s.out, s.max_tokens, _f(s.arrival)] for s in specs]}
    end = rec_cls.checkpoint(sim.sched)
    end["end"] = True
    end["stats"] = dict(sorted(sim.ctrl_stats.items()))
    end["pd"] = {k: v for k, v in sorted(sim.pd_stats.items()) if v}
    end["sched"] = dict(sorted(sim.sched.stats.items()))
    end["kv"] = dict(sorted(sim.sched.kv_cache_manager.stats.items()))
    done = [[uid[r.request_id], _f(r.token_times[0]), _f(r.done), len(r.token_times), r.num_preemptions]
            for r in sim.reqs]
    body = [head] + lines + [end, {"log": sim.log}, {"done": done}]
    text = "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in body)
    st = sim.ctrl_stats
    summary = {"scenario": scenario, "seed": seed, "gpu_speed_factor": speed, "scheduler": sched_params,
               "requests": len(specs),
               "schedule_calls": len([x for x in lines if "p" in x]), "executed_steps": len(sim.steps),
               "empty_steps": sim.empty_steps, "makespan_s": _f(max(r.done for r in sim.reqs)),
               "settle": {"hold_steps": st.get("settle_steps", 0), "episodes": st.get("settle_episodes", 0)},
               "decisions": {k: st.get(k, 0) for k in ("edf_reorders", "shed_reorders", "bank_steps", "sprint_steps",
                                                       "sprint_shared_steps", "ready_first_steps", "sib_steps",
                                                       "oc_admits", "oc_paced", "tmax_capped_steps", "parity_steps")},
               "prefix_defer": {k: v for k, v in sorted(sim.pd_stats.items()) if v},
               "sha256": hashlib.sha256(text.encode()).hexdigest()}
    return text, summary


def _write_xz(path: Path, text: str) -> None:
    path.write_bytes(lzma.compress(text.encode(), format=lzma.FORMAT_XZ, preset=9))


def read_fixture(fixtures: Path, case: str) -> str:
    """The trace text of a case (the tests compare text, never compressed bytes)."""
    return lzma.decompress((fixtures / f"{case}.jsonl.xz").read_bytes()).decode()


def first_difference(old: str, new: str) -> str:
    a, b = old.splitlines(), new.splitlines()
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            calls = sum(1 for ln in a[:i] if ln.startswith('{"t"'))
            return f"line {i + 1} (schedule call {calls + 1}):\n  fixture: {x[:600]}\n  now:     {y[:600]}"
    return f"length: fixture {len(a)} lines, now {len(b)} lines (the common part is identical)"


def environment() -> dict:
    """What the trace bits depend on besides the code: the step model's least squares (numpy -> BLAS / LAPACK) and
    the float formatting / libm of the interpreter."""
    import numpy
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "machine": platform.machine()}
    try:
        cfg = numpy.show_config(mode="dicts")
        deps = cfg.get("Build Dependencies", {})
        env["blas"] = "%s %s" % (deps.get("blas", {}).get("name"), deps.get("blas", {}).get("version"))
        env["lapack"] = "%s %s" % (deps.get("lapack", {}).get("name"), deps.get("lapack", {}).get("version"))
    except Exception:  # noqa: BLE001 - older numpy: the version above has to do
        pass
    return env


_OPTIONS_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from hermes.scheduler import prefix_defer, slo_controller
def opts(m):
    return {k: [type(v).__name__, v] for k, v in sorted(vars(m).items())
            if k.isupper() and isinstance(v, (bool, int, float, str))}
json.dump({"slo_controller": opts(slo_controller), "prefix_defer": opts(prefix_defer)}, sys.stdout)
"""


def option_parity(cs, root: Path) -> list[str]:
    """Differences between the options the simulator installs and the ones the plugin gets in production: a fresh
    import of both modules (child process) under the HERMES_* / VLLM_* environment the launcher builds for the
    production config. Empty = the traces run the production option set."""
    import subprocess
    sys.path.insert(0, str(root / "src"))
    from hermes.server import launch
    env = launch.feature_env(launch.load_config(root / PRODUCTION))
    env = {k: v for k, v in env.items() if k.startswith(("HERMES_", "VLLM_"))}
    p = subprocess.run([sys.executable, "-c", _OPTIONS_CHILD, str(root / "src")], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", **env}, check=True)
    fresh = json.loads(p.stdout)

    def opts(m):
        return {k: [type(v).__name__, v] for k, v in sorted(vars(m).items())
                if k.isupper() and isinstance(v, (bool, int, float, str))}
    with cs.controller_env(cs.policy_from_config(root / PRODUCTION), cs.Clock(), []):
        sim = {"slo_controller": opts(cs.slo), "prefix_defer": opts(cs.prefix_defer)}
    sim = json.loads(json.dumps(sim))
    out = []
    for mod in fresh:
        for k in sorted(set(fresh[mod]) | set(sim[mod])):
            if fresh[mod].get(k) != sim[mod].get(k):
                out.append(f"{mod}.{k}: production {fresh[mod].get(k)}, simulator {sim[mod].get(k)}")
    return out


def run_case(cs, root: Path, case: str) -> tuple[str, dict]:
    name, scenario, seed, speed, spec = next(c for c in CASES if c[0] == case)
    return trace(cs, root, scenario, seed, speed, spec)


def coverage(cs, root: Path, names: list[str]) -> str:
    """Lines of slo_controller / prefix_defer functions the cases execute (sys.monitoring, Python >= 3.12): what the
    traces can and cannot see. Module-level lines (run at import) are not counted."""
    import ast
    import collections
    import types
    mon = sys.monitoring
    files = {str(Path(m.__file__).resolve()): m for m in (cs.slo, cs.prefix_defer)}
    hit = collections.defaultdict(set)

    def on_line(code, line):
        if code.co_filename in files:
            hit[code.co_filename].add(line)
        return mon.DISABLE

    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "decision_trace coverage")
    try:
        mon.register_callback(tool, mon.events.LINE, on_line)
        mon.set_events(tool, mon.events.LINE)
        for name in names:
            run_case(cs, root, name)
    finally:
        mon.set_events(tool, 0)
        mon.free_tool_id(tool)

    def lines_of(code):
        out = {ln for _, _, ln in code.co_lines() if ln}
        for c in code.co_consts:
            if isinstance(c, types.CodeType):
                out |= lines_of(c)
        return out
    report = []
    for f in sorted(files):
        text = Path(f).read_text()
        tree = ast.parse(text)
        top, funcs = set(), []
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                top.add(n.lineno)
            else:
                top |= set(range(n.lineno, n.end_lineno + 1))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.append((n.lineno, n.end_lineno, n.name))
        body = lines_of(compile(text, f, "exec")) - top
        missed = collections.Counter()
        for ln in sorted(body - hit[f]):
            inner = [fn for fn in funcs if fn[0] <= ln <= fn[1]]
            missed[min(inner, key=lambda x: x[1] - x[0])[2] if inner else "?"] += 1
        report.append(f"{Path(f).name}: {len(body & hit[f])} of {len(body)} function lines executed; not executed, "
                      f"by innermost function: " + ", ".join(f"{k} {v}" for k, v in missed.most_common()))
    return "\n".join(report)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--coverage", action="store_true", help="which controller lines the cases execute (no check)")
    ap.add_argument("--root", type=Path, default=ROOT, help="checkout whose src/ and benchmarks/sim are driven")
    ap.add_argument("--fixtures", type=Path, default=FIXTURES)
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args(argv)
    cs = _load(args.root)
    parity = option_parity(cs, args.root)
    if parity:
        print("the simulator does NOT run the production option set:\n  " + "\n  ".join(parity))
        return 1
    names = args.cases or [c[0] for c in CASES]
    if args.coverage:
        print(coverage(cs, args.root, names))
        return 0
    index = {"what": "controller decision traces, see tests/characterization/decision_trace.py",
             "label": "MODEL (ctrl_sim): fixtures of code behaviour, not measurements",
             "policy_config": PRODUCTION, "environment": environment(),
             "production_scheduler": production_scheduler(cs, args.root), "cases": {}}
    bad = 0
    if args.write:
        args.fixtures.mkdir(parents=True, exist_ok=True)
    for name in names:
        text, summary = run_case(cs, args.root, name)
        index["cases"][name] = summary
        if args.write:
            _write_xz(args.fixtures / f"{name}.jsonl.xz", text)
        else:
            old = read_fixture(args.fixtures, name)
            if old != text:
                bad += 1
                print(f"{name}: DIFFERENT at {first_difference(old, text)}")
    if args.write:
        if args.cases is None:
            (args.fixtures / "index.json").write_text(json.dumps(index, indent=1) + "\n")
        print(f"wrote {len(names)} traces to {args.fixtures}")
        return 0
    print(f"decision traces: {len(names) - bad} of {len(names)} identical" + (
        "" if not bad else f" (fixture environment {json.loads((args.fixtures / 'index.json').read_text())['environment']}, "
                           f"this one {environment()})"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
