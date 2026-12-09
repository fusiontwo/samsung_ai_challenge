"""hard_sim sprint policy (models HERMES_SLO_SPRINT): short requests early in their output decode alone."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks/sim"))
import hard_sim as hs  # noqa: E402


def _engine(sprint_n):
    reqs = [hs.Req(0, 1, 0.0, 10_000, 9_000, 200, 1200), hs.Req(1, 1, 0.0, 10_100, 9_000, 20, 128),
            hs.Req(2, 2, 0.0, 50_000, 49_000, 200, 1200)]
    c = hs.CostX()
    e = hs.Engine(reqs, c, hs.Policy(chunk=8192, sprint_n=sprint_n, sprint_t=1.0), pool_tokens=400_000,
                  single=hs.single_run(reqs, c), gdn_seq_tokens=0)
    for r in reqs[:2]:
        r.state, r.computed, r.produced, r.first = "decode", r.prompt, 2, 0.0
    reqs[2].state = "waiting"
    return e


def test_sprint_step_decodes_only_the_short_request():
    e = _engine(32)
    plan, decs = e._plan()
    assert plan == [] and [r.rid for r in decs] == [1]


def test_no_sprint_when_off_or_expired():
    e = _engine(0)
    plan, decs = e._plan()
    assert {r.rid for r in decs} == {0, 1} and plan          # prefill of the waiting request rides along
    e = _engine(32)
    e.t = 2.0                                                 # sprint window (1.0 s) over
    plan, decs = e._plan()
    assert {r.rid for r in decs} == {0, 1}
