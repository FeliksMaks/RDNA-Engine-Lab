"""Compare JSONL result files in order. Require identical generated IDs."""
import argparse
import json
from pathlib import Path
from statistics import median

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+", type=Path, help="bench.py outputs with identical ordered prompts")
args = p.parse_args()
reference = None
for path in args.files:
    runs = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["run"] < 0:
            continue
        batch = runs.setdefault(row["run"], [])
        if row["prompt"] != len(batch):
            raise SystemExit(f"{path} missing or duplicate prompt")
        batch.append(row)
    if not runs:
        raise SystemExit(f"{path} empty")
    for run, rows in runs.items():
        key = [(r["size"], r["n"], r["sha256"]) for r in rows]
        if reference is None:
            reference = key
        if key != reference:
            raise SystemExit(f"{path} run {run} differs from first run of {args.files[0]}")
    rates = [median(r[i]["tps"] for r in runs.values()) for i in range(len(reference))]
    print(path, len(runs), "runs, median tok/s", *rates)
print("All generated token hashes match.")
