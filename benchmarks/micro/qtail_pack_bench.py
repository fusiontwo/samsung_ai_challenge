import importlib, os, json, torch
HQ, HKV, D, PAGE = 16, 4, 256, 64
dev = torch.device("cuda")
def t(fn, it=10):
    fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(it): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / it
rows = []
for P in (65536, 196608):
    npg = (P + 2048) // PAGE + 2
    kv = (torch.randn(npg, HKV, PAGE, 2 * D, device=dev) * 0.5).to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1); pages = torch.randperm(npg, device=dev).to(torch.int32)
    for C in (16, 64, 256, 512, 1024):
        q = torch.randn(C, HQ, D, device=dev, dtype=torch.bfloat16); out = torch.empty_like(q)
        r = {"P": P, "C": C}
        for pr in (0, 2048):
            os.environ["HERMES_SEG_FA2_PACK_ROWS"] = str(pr)
            import hermes.kernels.seg_fa2 as m; m = importlib.reload(m)
            seg = m.SegFA2(HKV, D, seg_tokens=16384, max_chunk=8192, device=dev, q_chunk=8192)
            r["pack%d_ms" % pr] = t(lambda: seg.run_one(q, k, v, pages, P, C, D ** -0.5, 1.0, 1.0, out))
        r["speedup"] = r["pack0_ms"] / r["pack2048_ms"]
        rows.append(r); print(json.dumps(r), flush=True)
    del kv, k, v
json.dump({"gpu": torch.cuda.get_device_name(), "rows": rows}, open("/w/results/dev-rtx5080/bubble_bench/qtail_pack.json", "w"), indent=1)
