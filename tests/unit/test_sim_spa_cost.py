"""SPA (sparse prefill attention) cost model in benchmarks/sim/hard_sim.py [model, CPU only]."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sim"))
from hard_sim import COSTS, CostX  # noqa: E402

PIECES = [(0, 8192), (20_000, 7616), (32_768, 7616), (100_000, 7616), (240_000, 4000), (65_536, 1024),
          (200_000, 1500)]


def old_step(c, prefill, decode_ctx):
    """CostX.step as of v1.0.3 (commit 9c24801), before SPA."""
    n_pf = sum(n for _, n in prefill)
    n_tok = n_pf + len(decode_ctx)
    if n_tok == 0:
        return 0.0
    t = c.t0_prefill if n_pf else c.t0_decode
    lin_tok = n_tok - n_pf * c.p_lin_dead_frac
    t += max(c.weight_bytes / c.bw, 2 * c.p_lin * lin_tok / c.f_gemm)
    attn = 0.0
    for s, n in prefill:
        a = 16384.0 * c.attn_layers * n * (s + n / 2)
        attn += a * (c.attn_keep if s + n > c.attn_keep_min_ctx else 1.0)
    t += attn / c.f_attn * c.fp8_attn_penalty
    t += n_pf * c.gdn_us_per_token * 1e-6
    t += sum(decode_ctx) * c.kv_bytes_per_token / c.bw
    return t


def dense_attn(c, s, n):
    return 16384.0 * c.attn_layers * n * (s + n / 2) / c.f_attn * c.fp8_attn_penalty


def test_spa_off_is_old_formula_bit_for_bit():
    rng = random.Random(0)
    for name, (kw, _) in COSTS.items():
        if kw.get("spa") or kw.get("attn_sms"):
            continue
        c = CostX(**kw)
        for _ in range(200):
            pf = [rng.choice(PIECES) for _ in range(rng.randint(0, 3))]
            dc = [rng.randint(1_000, 250_000) for _ in range(rng.randint(0, 16))]
            assert c.step(pf, dc) == old_step(c, pf, dc), name


def test_spa_rho1_full_tail_equals_dense():
    for s, n in PIECES:
        # tail covers the whole chunk: no sparse rows, the piece takes the dense path
        c = CostX(attn_layers=7.0, spa=True, spa_rho=1.0, spa_tail=n)
        assert not c.spa_applies(s, n)
        assert abs(c.step([(s, n)], []) - CostX(attn_layers=7.0).step([(s, n)], [])) < 1e-9
        tail, sparse, _, _ = c.spa_piece(s, n)
        assert sparse == 0 and abs(tail - dense_attn(c, s, n)) < 1e-9
        # rho = 1 with a partial tail computes exactly the dense FLOPs (only eta / selector / sync differ)
        if s >= 5120 and n > 1024:
            c = CostX(attn_layers=7.0, spa=True, spa_rho=1.0, spa_eta=1.0)
            tail, sparse, _, _ = c.spa_piece(s, n)
            assert abs(tail + sparse - dense_attn(c, s, n)) < 1e-9


def test_spa_monotone_in_rho_and_cheaper_on_long_context():
    for s, n in [(32_768, 7616), (100_000, 7616), (240_000, 4000)]:
        times = [CostX(attn_layers=7.0, spa=True, spa_rho=r).step([(s, n)], []) for r in (0.0, 0.05, 0.1, 0.2, 0.5, 1)]
        assert all(a < b for a, b in zip(times, times[1:]))
        assert times[2] < CostX(attn_layers=7.0).step([(s, n)], [])
    # below spa_min_ctx nothing changes
    assert CostX(attn_layers=7.0, spa=True).step([(20_000, 7616)], []) == CostX(attn_layers=7.0).step([(20_000, 7616)], [])


def test_components_sum_to_step():
    c = CostX(attn_layers=7.0, spa=True, spa_rho=0.1)
    pf, dc = [(100_000, 3000), (10_000, 4000)], [50_000, 120_000]
    assert abs(sum(c.components(pf, dc).values()) - c.step(pf, dc)) < 1e-12


def test_spa_tail_mid_only_on_non_final_chunks():
    s, n = 100_000, 7616
    base = CostX(attn_layers=7.0, spa=True, spa_rho=0.2)
    mid = CostX(attn_layers=7.0, spa=True, spa_rho=0.2, spa_tail_mid=0)
    # final chunks (and 2-tuples, which count as final) keep the 1024-row dense tail
    assert mid.step([(s, n, True)], []) == mid.step([(s, n)], []) == base.step([(s, n, True)], [])
    # default spa_tail_mid (None) = spa_tail: the final flag changes nothing
    assert base.step([(s, n, False)], []) == base.step([(s, n, True)], [])
    # non-final chunk with tail_mid = 0: no dense tail, all rows sparse, cheaper
    tail, sparse, _, _ = mid.spa_piece(s, n, final=False)
    assert tail == 0 and sparse > 0
    assert mid.step([(s, n, False)], []) < mid.step([(s, n, True)], [])
    # a small non-final chunk (n <= spa_tail) gets SPA only with the smaller mid tail
    assert not mid.spa_applies(s, 1000, final=True) and mid.spa_applies(s, 1000, final=False)
    # spa off: the flag is ignored and the old formula holds
    off = CostX(attn_layers=7.0, spa_tail_mid=0)
    assert off.step([(s, n, False)], [5000]) == old_step(off, [(s, n)], [5000])


def test_occupancy_model():
    """FA2 occupancy term: full chunks unchanged, short pieces slower, KV packing recovers (never above 1.01)."""
    c, cp = CostX(attn_sms=108), CostX(attn_sms=108, attn_pack=True)
    assert c.occ(100_000, 7616) == 1.0 and cp.occ(100_000, 7616) == 1.0
    assert c.occ(100_000, 256) < 0.7 and cp.occ(100_000, 256) > 0.95
    assert c.occ(100_000, 64) < cp.occ(100_000, 64) <= 3.2 * c.occ(100_000, 64) + 1e-9
    assert cp.occ(1_000, 256) == c.occ(1_000, 256)       # too few keys to split
    assert CostX().occ(100_000, 64) == 1.0               # off by default
