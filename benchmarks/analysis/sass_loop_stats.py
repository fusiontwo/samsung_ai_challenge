"""Static SASS of the attention probe kernels: per kernel, the largest loop (backward branch) and its instruction mix.

Usage (cuobjdump of the toolkit in the golden image): cuobjdump -sass attn_probe.so > sass.txt;
python3 sass_loop_stats.py sass.txt [--match ksq_kernel,fa2_probe_kernel] [--json out.json]
"""
import argparse
import json
import re
import subprocess

CLASSES = {"HMMA": r"^HMMA", "LDSM": r"^LDSM", "LDS": r"^LDS(\.|$)", "STS": r"^STS", "LDGSTS": r"^LDGSTS", "MUFU": r"^MUFU",
           "BAR": r"^BAR", "SHFL": r"^SHFL", "FP32": r"^(FFMA|FMUL|FADD|FMNMX|FSETP|FSEL)", "SEL": r"^(SEL|FSEL)",
           "MOV": r"^MOV", "VOTE": r"^VOTE", "BRA": r"^BRA"}


def parse(text):
    funcs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)([^;]*);", line)
        if m and cur:
            funcs[cur].append((int(m.group(1), 16), m.group(3), m.group(4)))
    return funcs


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout.split("\n")
        return dict(zip(names, out))
    except Exception:
        return {n: n for n in names}


def loop_stats(ins):
    best = None
    for addr, op, rest in ins:
        if op.startswith("BRA"):
            m = re.search(r"0x([0-9a-f]+)", rest)
            if m and int(m.group(1), 16) < addr:
                lo = int(m.group(1), 16)
                body = [x for x in ins if lo <= x[0] <= addr]
                if best is None or len(body) > len(best):
                    best = body
    if not best:
        return None
    d = {"instructions": len(best)}
    for k, pat in CLASSES.items():
        d[k] = sum(1 for _, op, _ in best if re.match(pat, op))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sass")
    ap.add_argument("--match", default="")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    funcs = parse(open(a.sass).read())
    dm = demangle(list(funcs))
    res = {}
    for f, ins in funcs.items():
        if a.match and not any(s in f for s in a.match.split(",")):
            continue
        st = loop_stats(ins)
        res[dm[f]] = {"kernel_instructions": len(ins), "main_loop": st}
        print("%-110s total %5d loop %s" % (dm[f][:110], len(ins), st))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
