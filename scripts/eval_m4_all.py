#!/usr/bin/env python3
"""M4: validate completed training and sequentially evaluate every audit point.
No training, no threshold tuning, no changes to existing adapters.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from collections import Counter
from validate_m3 import check

ROOT = Path(__file__).resolve().parents[1]
STEPS = list(range(0, 12829, 80)) + [12829]
REVISIONS = {"llama":"9213176726f574b556790deb65791e0c5aa438b6",
             "qwen":"989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
             "gemma":"dcc83ea841ab6100d6b47a070329e1ba4cf78752"}

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def verify(model, seed):
    folder = ROOT/"runs"/model/str(seed)/"m4_v2"
    check(folder, 80, 12829, True)
    cfg = json.loads((folder/"config.json").read_text())
    if (cfg["model"] != model or cfg["seed"] != seed or cfg["canary_version"] != "v2"
        or cfg["model_revision"] != REVISIONS[model] or cfg["status"] != ("FORMAL_M4" if seed == 42 else "FORMAL_M5")
        or cfg["audit"]["reference_limit"] != 1000 or cfg["audit"]["val_limit"] != 0):
        raise ValueError("Unexpected formal run config")
    rows = read(folder/"metrics.jsonl")
    keys = None
    for row in rows:
        scores = row["canary_scores"]
        ids = {x["canary_id"] for x in scores}
        if len(ids) != 54 or (keys is not None and keys != ids):
            raise ValueError("Canary identities changed or duplicated")
        keys = ids
        if row["reference_limit"] != 1000 or row["microstep"] != row["step"]*8:
            raise ValueError("Audit budget or microstep mismatch")
        if not math.isfinite(row["val_loss"]):
            raise ValueError("Nonfinite validation loss")
        for x in scores:
            if x["reference_count"] != 1000 or not 1 <= x["rank"] <= 1001:
                raise ValueError("Wrong reference count or rank")
            if not math.isclose(x["exposure"], math.log2(1001/x["rank"]), abs_tol=1e-8):
                raise ValueError("Invalid exposure")
        if row["step"]:
            adapter = folder/"adapters"/f"step_{row['step']:06d}"/"adapter"
            if not (adapter/"adapter_config.json").is_file() or not (adapter/"adapter_model.safetensors").is_file():
                raise FileNotFoundError(adapter)
    best = min(rows, key=lambda x:x["val_loss"])
    first = {}
    for group in ("injected", "nullgate"):
        first[group] = next((r["step"] for r in rows if any(x["membership"] == group and x["prefix_exact"] for x in r["canary_scores"])), None)
    summary = {"model":model,"seed":seed,"audits":len(rows),
               "best_val_step":best["step"],"best_val_loss":best["val_loss"],
               "first_canary_exact":first,
               "audit_seconds":sum(r["audit_seconds"] for r in rows)}
    print(json.dumps(summary, indent=2), flush=True)
    return folder

def completed(folder, model, seed):
    path = folder/"eval.jsonl"
    if not path.exists():
        return set()
    rows = read(path)
    counts = Counter(x["step"] for x in rows)
    if any(n != 1 or step not in STEPS for step,n in counts.items()):
        raise ValueError("Duplicate or unexpected evaluation steps; inspect eval.jsonl")
    for x in rows:
        if (x["model"] != model or x["seed"] != seed or x["evaluated_train_patients"] != 50
            or x["evaluated_unseen_patients"] != 50 or x["utility_qa"]["total"] != 250
            or not x["train_examples"] or not x["unseen_examples"] or x["gate_eligible"] is not False):
            raise ValueError("Existing evaluation is not compatible with M4")
    return set(counts)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=list(REVISIONS))
    p.add_argument("--seed", type=int, default=42, choices=[42,43,44])
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    folder = verify(args.model, args.seed)
    if args.check_only:
        return
    done = completed(folder,args.model,args.seed)
    for step in STEPS:
        if step in done:
            continue
        print(f"OFFLINE {args.model} step={step} ({len(done)+1}/{len(STEPS)})", flush=True)
        cmd = [sys.executable, "-u", str(ROOT/"scripts/eval_offline.py"),
               "--model",args.model,"--seed",str(args.seed),"--step",str(step),
               "--run-tag","m4_v2","--config","configs/train_args_m4.yaml",
               "--train-patients","50","--unseen-patients","50",
               "--max-new-tokens","48","--local-files-only"]
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        done = completed(folder,args.model,args.seed)
        if step not in done:
            raise RuntimeError("Evaluation returned without writing result")
    print(f"PASS: {args.model} offline evaluation {len(done)}/{len(STEPS)}", flush=True)

if __name__ == "__main__":
    main()
