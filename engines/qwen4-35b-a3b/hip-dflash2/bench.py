"""Measure a single Maya stdio server on comma-separated ID files."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--ids", action="append", required=True, type=Path)
p.add_argument("--save", type=Path)
p.add_argument("--spec", type=int, choices=range(1,9))
p.add_argument("--tokens", type=int, default=256)
p.add_argument("--repeat", type=int, default=1)
p.add_argument("cmd", nargs=argparse.REMAINDER)
a = p.parse_args()
prompts = [",".join(str(int(x)) for x in f.read_text().strip().split(",")) for f in a.ids]
s = subprocess.Popen(a.cmd[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def line():
    v = s.stdout.readline()
    if not v or v.startswith("ERR "):
        raise RuntimeError(v or "unexpected end of stream")
    return v.split()
try:
    while line()[0] != "READY":
        pass
    for run in range(-1, a.repeat):
        for i, ids in enumerate(prompts if run>=0 else prompts[:1]):
            n = a.tokens if run>=0 else 32
            spec = f" spec={a.spec}" if a.spec else ""
            s.stdin.write(f"GEN {n} temperature=0 cold=1{spec} {ids}\n")
            s.stdin.flush()
            tokens = []
            while True:
                fields = line()
                if fields[0] == "T":
                    tokens.append(int(fields[1]))
                if fields[0] == "DONE":
                    break
            if int(fields[1]) != len(tokens) or len(tokens)!=n or fields[5]!="length" or int(fields[8]):
                raise RuntimeError(f"short or reused request {fields}")
            if a.save and run>=0:
                a.save.mkdir(exist_ok=True, parents=True)
                (a.save / f"{run}-{i}.txt").write_text(",".join(map(str,tokens)))
            digest = hashlib.sha256(",".join(map(str,tokens)).encode()).hexdigest()
            print(json.dumps(dict(run=run, prompt=i, size=int(fields[2]), n=n, pp_ms=float(fields[3]),
                                  ms=float(fields[4]), tps=round(n*1000/float(fields[4]),2), kept=int(fields[6]),
                                  offered=int(fields[7]), sha256=digest)),flush=True)
finally:
    if s.poll() is None:
        try:
            s.stdin.write("QUIT\n")
            s.stdin.flush()
        except BrokenPipeError:
            pass
    if s.wait(timeout=45):
        sys.exit(1)
