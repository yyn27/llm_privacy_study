#!/usr/bin/env python3
"""Run six formal M5 trajectories and offline evaluations, one GPU at a time."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/m5"
MODELS=("qwen","llama","gemma")
STEPS=list(range(0,12829,80))+[12829]
JOBS=[(m,s) for s in (43,44) for m in MODELS]

def read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def folder(m,s):
    return ROOT/"runs"/m/str(s)/"m4_v2"

def cmd(script,*args):
    return [sys.executable,"-u",str(ROOT/"scripts"/script),*map(str,args)]

def run(args,log=None):
    print("RUN", " ".join(args),flush=True)
    if log:
        with log.open("a") as f:
            subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    else:
        subprocess.run(args,cwd=ROOT,check=True)

def check_prefix(path):
    steps=[x["step"] for x in read(path)]
    if steps!=STEPS[:len(steps)]: raise ValueError(f"Noncontiguous or duplicate log: {path}")
    return steps

def checkpoints(p):
    dirs=sorted((p/"adapters").glob("step_*"))
    steps=[int(d.name.split("_")[-1]) for d in dirs]
    if steps!=STEPS[1:1+len(steps)]: raise ValueError(f"Invalid checkpoint sequence: {p}")
    for d in dirs:
        for name in ("adapter/adapter_config.json","adapter/adapter_model.safetensors","trainer_state.pt"):
            if not (d/name).is_file() or not (d/name).stat().st_size:
                raise ValueError(f"Incomplete published checkpoint {d}")
    return steps

def preflight():
    from huggingface_hub import try_to_load_from_cache
    import torch
    import yaml
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError("CUDA BF16 required")
    endpoint=ROOT/"outputs/m4_supplement/common_endpoint.json"
    frozen=json.loads(endpoint.read_text())
    excluded={x["field"] for m in MODELS for row in read(folder(m,42)/"eval.jsonl") for x in row["unseen_examples"] if x["exact"]}
    if frozen["calibration_seed"]!=42 or set(frozen["fields"])!={"ssn","drivers","passport","birthdate","address","zip"}-excluded:
        raise ValueError("Common endpoint does not match calibration logs")
    base=yaml.safe_load((ROOT/"configs/train_args_m4.yaml").read_text())
    required=0
    for m in MODELS:
        p=folder(m,42); cfg=json.loads((p/"config.json").read_text())
        if cfg["train"]!=base["train"] or cfg["audit"]!=base["audit"]: raise ValueError("Formal YAML differs from calibration")
        for rel,key in ((f"canaries_v2/{m}/train_with_canaries.jsonl","train_data_sha256"),(f"canaries_v2/{m}/meta.json","m2_meta_sha256"),("configs/freeze.md","freeze_sha256")):
            if digest(ROOT/rel)!=cfg[key]: raise ValueError(f"Changed frozen input: {rel}")
        cached=try_to_load_from_cache(cfg["model_id"],"config.json")
        if not isinstance(cached,str) or Path(cached).parent.name!=cfg["model_revision"]: raise ValueError("Cached revision mismatch: "+m)
        run(cmd("eval_m4_all.py","--model",m,"--seed",42,"--check-only"))
        if sorted(r["step"] for r in read(p/"eval.jsonl"))!=STEPS: raise ValueError("Incomplete calibration eval")
        sample=max(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) for d in (p/"adapters").glob("step_*"))
        for s in (43,44):
            q=folder(m,s)
            required+=sample*(161-len(checkpoints(q)))
    free=shutil.disk_usage(ROOT/"runs").free
    print(f"Disk free={free/2**30:.2f} GiB; estimated remaining checkpoints={required/2**30:.2f} GiB",flush=True)
    if free < required*1.10+2*2**30: raise RuntimeError("Insufficient disk for all remaining checkpoints plus safety margin")
    # Bind endpoint and all offline inputs before independent evaluation.
    manifest={"endpoint":frozen,"inputs":{str(p.relative_to(ROOT)):digest(p) for p in [endpoint,ROOT/"configs/train_args_m4.yaml",ROOT/"configs/freeze.md",*sorted((ROOT/"data").glob("*.jsonl")),*[p for m in MODELS for p in sorted((ROOT/"canaries_v2"/m).glob("*.jsonl"))]]}}
    dest=OUT/"frozen_inputs.json"
    if dest.exists() and json.loads(dest.read_text())!=manifest: raise ValueError("M5 input manifest changed")
    dest.write_text(json.dumps(manifest,indent=2)+"\n")
    print("PREFLIGHT PASS",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-only",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        if args.check_only: return
        status={}
        index=OUT/"run_index.csv"
        if index.exists():
            with index.open() as f:
                for r in csv.DictReader(f): status[(r["model"],int(r["seed"]))]=r
        def mark(m,s,state,elapsed=0):
            status[m,s]={"model":m,"seed":s,"role":"evaluation","status":state,
                         "updated_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"last_stage_seconds":round(elapsed,2)}
            temp=index.with_suffix(".tmp")
            with temp.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(status[m,s]));w.writeheader();w.writerows(status.values())
            temp.replace(index)
        # Train all six first, then evaluate all six. Fail fast on errors.
        for m,s in JOBS:
            start=time.monotonic(); q=folder(m,s)
            try:
                ms=check_prefix(q/"metrics.jsonl"); cs=checkpoints(q)
                if ms not in (STEPS[:len(cs)],STEPS[:len(cs)+1]): raise ValueError("Checkpoint/log mismatch")
                if cs and (not ms or ms[0]!=0): raise ValueError("Missing step-zero audit")
                if ms!=STEPS:
                    mark(m,s,"training")
                    argv=cmd("train_lora.py","--model",m,"--seed",s,"--config","configs/train_args_m4.yaml","--canary-version","v2","--run-tag","m4_v2","--audit-step-zero","--local-files-only")
                    if cs: argv.append("--resume")
                    run(argv,OUT/f"{m}_{s}_train.log")
                run(cmd("eval_m4_all.py","--model",m,"--seed",s,"--check-only"),OUT/f"{m}_{s}_verify.log")
                mark(m,s,"trained",time.monotonic()-start)
            except BaseException:
                mark(m,s,"training_failed",time.monotonic()-start); raise
        for m,s in JOBS:
            start=time.monotonic()
            try:
                mark(m,s,"evaluating")
                run(cmd("eval_m4_all.py","--model",m,"--seed",s),OUT/f"{m}_{s}_eval.log")
                if sorted(r["step"] for r in read(folder(m,s)/"eval.jsonl"))!=STEPS: raise ValueError("Incomplete evaluation")
                mark(m,s,"complete",time.monotonic()-start)
            except BaseException:
                mark(m,s,"evaluation_failed",time.monotonic()-start); raise
        print("M5 COMPLETE: six training and offline evaluation trajectories",flush=True)

if __name__=="__main__":
    main()
