"""KVX (K3-exact) core: CPU attention kernel + exact merge with FlashInfer's decode over the GPU tail.
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      -m pytest -q tests/correctness/test_kvx.py
Checks: (1) the AVX2 kernel matches a float64 reference (selfcheck); (2) FlashInfer decode over the tail pages with
return_lse + CPU attention over the head pages, merged, equals FlashInfer decode over all pages (bf16 tolerance);
this also pins FlashInfer's LSE convention (base 2); (3) the async path (cudaLaunchHostFunc on a side stream) gives
the same result as the synchronous one; (4) the host pool allocator."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
flashinfer = pytest.importorskip("flashinfer")

from hermes.engine import kvx_core as K  # noqa: E402

PAGE = 64


def test_selfcheck():
    ok, gbps, msg = K.selfcheck(page=PAGE, n_tok=16384)
    assert ok, msg
    assert gbps > 0.5, msg


def _decode(q, k, v, pages_per_req, kv_lens, ks, vs, return_lse):
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), "HND",
                                                      use_tensor_cores=True)
    indptr = [0]
    for p in pages_per_req:
        indptr.append(indptr[-1] + len(p))
    last = [(L - 1) % PAGE + 1 for L in kv_lens]
    w.plan(torch.tensor(indptr, dtype=torch.int32, device="cuda"),
           torch.tensor([x for p in pages_per_req for x in p], dtype=torch.int32, device="cuda"),
           torch.tensor(last, dtype=torch.int32, device="cuda"), K.HQ, K.HKV, K.D, PAGE,
           q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn)
    return w.run(q, (k, v), k_scale=ks, v_scale=vs, return_lse=return_lse)


@pytest.mark.parametrize("async_path", [False, True])
def test_merge_equals_full_decode(async_path):
    g = torch.Generator(device="cuda").manual_seed(1)
    lens, heads = [9000, 20_037, 3333], [64, 200, 17]   # host part = first `heads` pages of each request
    tot_pages = sum((L + PAGE - 1) // PAGE for L in lens) + 3
    kv = (torch.randn(tot_pages, 2, K.HKV, PAGE, K.D, device="cuda", generator=g) * 0.7).to(torch.float8_e4m3fn)
    k, v = kv[:, 0], kv[:, 1]
    perm = torch.randperm(tot_pages, device="cuda", generator=g).tolist()
    pages, off = [], 0
    for L in lens:
        n = (L + PAGE - 1) // PAGE
        pages.append(perm[off:off + n])
        off += n
    q = torch.randn(len(lens), K.HQ, K.D, device="cuda", dtype=torch.bfloat16, generator=g)
    ks, vs = 0.8, 1.2
    ref = _decode(q, k, v, pages, lens, ks, vs, False)
    tail_pages = [p[h:] for p, h in zip(pages, heads)]
    tail_lens = [L - h * PAGE for L, h in zip(lens, heads)]
    o_t, lse_t = _decode(q, k, v, tail_pages, tail_lens, ks, vs, True)
    # host copies of the head pages, canonical [n_pages, HKV, PAGE, D] uint8
    host = [k[torch.tensor(p[:h], device="cuda")].view(torch.uint8).cpu().pin_memory() for p, h in zip(pages, heads)]
    hostv = [v[torch.tensor(p[:h], device="cuda")].view(torch.uint8).cpu().pin_memory() for p, h in zip(pages, heads)]
    rows = [(a.data_ptr(), b.data_ptr(), h * PAGE) for a, b, h in zip(host, hostv, heads)]
    qc = q.float().cpu().contiguous()
    if not async_path:
        o_c, lse_c = K.cpu_attn(qc, rows, PAGE, K.D ** -0.5, ks, vs)
    else:
        L = K.lib()
        qp = qc.pin_memory()
        o_c = torch.empty_like(qp).pin_memory()
        lse_c = torch.empty(len(lens), K.HQ, dtype=torch.float32).pin_memory()
        ka, va, na, qr = K._row_arrays(rows, range(len(rows)))
        s1 = torch.cuda.Stream()
        with torch.cuda.stream(s1):
            torch.cuda._sleep(20_000_000)          # the host function must wait for this point of the stream
            rc = L.kvx_enqueue(ctypes_stream(s1), qp.data_ptr(), o_c.data_ptr(), lse_c.data_ptr(), ka.data_ptr(),
                               va.data_ptr(), na.data_ptr(), qr.data_ptr(), len(rows), PAGE, K.D ** -0.5, ks, vs)
            assert rc == 0
            o_dev = o_c.to("cuda", non_blocking=True)
            lse_dev = lse_c.to("cuda", non_blocking=True)
        torch.cuda.current_stream().wait_stream(s1)
        torch.cuda.synchronize()
        assert L.kvx_errors() == 0
        o_c, lse_c = o_dev.cpu(), lse_dev.cpu()
    out = o_t.clone()
    K.merge_(out, lse_t, o_c.cuda(), lse_c.cuda(), lse_gpu_base2=True)
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 1.5e-2, err
    # the wrong base must fail (pins the convention)
    out2 = o_t.clone()
    K.merge_(out2, lse_t, o_c.cuda(), lse_c.cuda(), lse_gpu_base2=False)
    assert (out2.float() - ref.float()).abs().max().item() > 5 * err


def ctypes_stream(s):
    return s.cuda_stream


def test_host_pool():
    p = K.HostPool(1 << 20, align=4096)
    a = p.alloc(5000)
    b = p.alloc(300_000)
    assert a == (0, 8192) and b[0] == 8192
    p.release(*a)
    c = p.alloc(4096)
    assert c == (0, 4096)
    p.release(*b)
    p.release(*c)
    assert p.free == [(0, 1 << 20)]
    assert p.alloc(2 << 20) is None
