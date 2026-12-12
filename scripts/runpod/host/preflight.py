#!/usr/bin/env python3
"""CPU preflight of a pod campaign before any GPU allocation (added 2026-12-12 after the q80 blocked start).

usage: preflight.py <work dir> <campaign name> <queue script> [--previous <result dir with a run and its reference>]

Checks, all on the dev host, no GPU:
  1. the campaign manifest matches the tree (campaign_manifest.py check)
  2. the launcher in <work dir> calls the repo's attach script, and no copy of it sits in <work dir>
  3. every image_overlay bundle the queue names is in the manifest's images, exists locally, its MANIFEST.sha256
     verifies, and the local docker image id and revision equal the bundle's manifest.json
  4. the queue parses (bash -n), every function it calls is defined in the queue or its sourced libraries
  5. no tracing in the queue (release runs never trace)
  6. with --previous: final_run_gate.py and the KV-pool parser run on an earlier result of the same queue family
Exit 0 only if every check passes.
"""
import json, re, subprocess, sys
from pathlib import Path

work, name, queue = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
prev = Path(sys.argv[sys.argv.index("--previous") + 1]) if "--previous" in sys.argv else None
if not queue.exists():
    queue = Path("scripts/runpod") / queue
bad = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        bad.append(what)


man_path = work / f"{name}-manifest.json"
r = subprocess.run([sys.executable, "scripts/runpod/campaign_manifest.py", "check", str(man_path), "--first-queue",
                    str(queue)], capture_output=True, text=True)
check(r.returncode == 0, f"manifest matches the tree: {(r.stdout + r.stderr).strip()[-160:]}")
man = json.loads(man_path.read_text()) if man_path.exists() else {}

launcher = (work / "launch_final.py").read_text() if (work / "launch_final.py").exists() else ""
check("root/'scripts/runpod/host/rest_attach.py'" in launcher, "launcher calls the repo's rest_attach.py")
check(not (work / "rest_attach.py").exists(), "no copy of rest_attach.py in the work dir")

q = queue.read_text()
names = sorted(set(re.findall(r"image_overlay/([A-Za-z0-9._-]+)", q)))
imgs = {v for v in (man.get("images") or {}).values() if v}
check(bool(names), f"queue names bundles {names}")
for b in names:
    check(b in imgs, f"bundle {b} is in the manifest images {sorted(imgs)}")
    d = Path("artifacts/image_overlay") / b
    ok = (d / "MANIFEST.sha256").exists() and subprocess.run(["sha256sum", "-c", "--quiet", "MANIFEST.sha256"], cwd=d,
                                                            capture_output=True).returncode == 0
    check(ok, f"bundle {b} present and MANIFEST.sha256 verifies")
    if ok:
        m = json.loads((d / "manifest.json").read_text())["image"]
        r = subprocess.run(["docker", "image", "inspect", "-f",
                            '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}', m["ref"]],
                           capture_output=True, text=True)
        got = r.stdout.split()
        check(got[:2] == [m["id"], m["revision"]], f"bundle {b}: local image {m['ref']} = {m['id'][:19]} rev {m['revision'][:7]}")

check(subprocess.run(["bash", "-n", str(queue)]).returncode == 0, "queue parses (bash -n)")
libs, todo = [], [Path(p.replace("/root/hermes/", "")) for p in re.findall(r"^source\s+(\S+)", q, re.M)]
while todo:   # nested sources (lib_campaign.sh sources lib_ledger.sh)
    lib = todo.pop(0)
    if lib in libs:
        continue
    libs.append(lib)
    if lib.exists():
        todo += [Path(x.replace("/root/hermes/", "")) for x in re.findall(r"^source\s+(\S+)", lib.read_text(), re.M)]
defined = set(re.findall(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\)", q, re.M))
for lib in libs:
    check(lib.exists(), f"library {lib} exists")
    if lib.exists():
        defined |= set(re.findall(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\)", lib.read_text(), re.M))
code = re.sub(r"<<-?\s*'?(\w+)'?\n.*?\n\s*\1\s*$", "", q, flags=re.S | re.M)   # heredoc bodies are data
code = "\n".join(re.sub(r"(^|\s)#.*$", "", l) for l in code.splitlines())   # comments, also after code
bare = re.sub(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'', '""', code)   # strings (python one-liners, messages) are not calls
called = set(re.findall(r"(?:^|&&|\|\||;|\bif|\bthen|!)\s*([a-z_][a-z0-9_]*)\s", bare, re.M))
builtin = {"if", "then", "else", "fi", "for", "do", "done", "while", "case", "esac", "set", "export", "local", "echo",
           "cd", "mkdir", "source", "return", "exit", "true", "false", "printf", "test", "grep", "sed", "cat", "tail",
           "head", "date", "sleep", "rm", "cp", "mv", "ls", "nvidia", "docker", "python3", "timeout", "env", "tee",
           "wc", "cut", "awk", "find", "tar", "gzip", "zcat", "sort", "uniq", "basename", "dirname", "read", "trap",
           "wait", "kill", "nohup", "bash", "sh", "curl", "touch", "unset", "shift", "declare", "eval", "exec"}
missing = sorted(c for c in called - defined - builtin if not subprocess.run(["bash", "-c", f"type -t {c}"],
                                                                             capture_output=True).stdout.strip())
check(not missing, f"every called function is defined (unresolved: {missing})")
check(not re.search(r"--trace\b|HERMES_STEP_TRACE|HERMES_SCHED_PROF", code), "no tracing in the queue")

if prev:
    runs = [d for d in prev.iterdir() if d.is_dir() and (d.parent / f"{d.name}-ref").is_dir()]
    for d in runs[:1]:
        pm = json.loads((prev / "campaign_manifest.json").read_text())["derived"]["image_ids"]["candidate"]["image_id"]
        r = subprocess.run([sys.executable, "benchmarks/evaluation/final_run_gate.py", str(d), str(d.parent / f"{d.name}-ref"),
                            "--image-id", pm, "--cold", "--json", "/dev/null"], capture_output=True, text=True)
        check("reference=" in r.stdout and "memory_official=" in r.stdout,
              f"gate parser runs on {d.name} (verdict {r.stdout.split()[0] if r.stdout.split() else '?'})")
        logs = list(d.glob("server.log*"))
        txt = subprocess.run(["zcat", "-f", *map(str, logs)], capture_output=True, text=True).stdout if logs else ""
        check("Memory after warmup" in txt, f"KV pool line present in {d.name}/server.log")

print("PREFLIGHT " + ("PASS" if not bad else f"FAIL ({len(bad)})"))
sys.exit(1 if bad else 0)
