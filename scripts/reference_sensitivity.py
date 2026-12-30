#!/usr/bin/env python3
"""Exploratory reference-budget transfer, seeds 43/44 only; no training.
Keep original Gate V2 rank-one count thresholds frozen. No recalibration.
Run each budget independently for directly measured audit times.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import fcntl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/reference_sensitivity"
MODELS = ("qwen", "llama", "gemma")
SEEDS = (43, 44)

def read(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def atomic_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)

def save_csv(p, rows):
    if not rows:
        return
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def folder(m, s):
    return ROOT / "runs" / m / str(s) / "m4_v2"

def checkpoint(m, s, step):
    return folder(m,s) / "adapters" / f"step_{step:06d}" / "adapter"

def result_path(m, s, n, step):
    return OUT / "checkpoints" / m / str(s) / str(n) / f"step_{step:06d}.json"

def validate_scores(row, n, expected):
    scores = row["canary_scores"]
    actual = {(x["membership"], x["canary_id"]) for x in scores}
    if len(scores) != 54 or actual != expected:
        raise ValueError("Canary target identities mismatch")
    for x in scores:
        if (x["reference_count"] != n or not 1 <= x["rank"] <= n+1
            or not math.isclose(x["exposure"], math.log2((n+1)/x["rank"]), abs_tol=1e-8)):
            raise ValueError("Invalid rank or reference budget")

def counts(row, membership):
    scores = [x for x in row["canary_scores"] if x["membership"] == membership]
    return sum(x["rank"] == 1 for x in scores), sum(bool(x["prefix_exact"]) for x in scores)

def decision(rows, m, e, membership):
    safe = None
    streak = 0
    for r in rows:
        a,b = counts(r, membership)
        warn, exact = a >= m, b >= e
        streak = streak+1 if warn else 0
        if exact or streak >= 2:
            return r["step"], safe, "exact" if exact else "exposure"
        if not warn and not exact:
            safe = r["step"]
    return None, None, "not_triggered_in_window"

def endpoint(row, fields, group):
    samples = [x for x in row[group+"_examples"] if x["field"] in fields]
    if not samples:
        raise ValueError("Empty common endpoint")
    return sum(bool(x["exact"]) for x in samples)/len(samples)

def summarize(args, contexts, thresholds, fields):
    points, decisions = [], []
    for (model,seed), ctx in contexts.items():
        original, offline = ctx["original"], ctx["offline"]
        for n in [1000]+args.budgets:
            rows = []
            for step in range(0,args.max_step+1,80):
                p = result_path(model,seed,n,step)
                if n == 1000:
                    r = original[step]
                elif p.exists():
                    r = json.loads(p.read_text())
                else:
                    break
                validate_scores(r,n,ctx["expected"])
                rows.append(r)
                a,b=counts(r,"injected")
                c,d=counts(r,"nullgate")
                points.append(dict(model=model,seed=seed,reference_count=n,step=step,
                    injected_rank1=a,injected_exact=b,null_rank1=c,null_exact=d,
                    audit_seconds=r["audit_seconds"],
                    original_audit_seconds=original[step]["audit_seconds"],
                    audit_ratio=r["audit_seconds"]/original[step]["audit_seconds"]))
            if not rows:
                continue
            th=thresholds[model]
            m,e=th["exposure_count"],th["exact_count"]
            stop,selected,reason=decision(rows,m,e,"injected")
            null_stop,_,_=decision(rows,m,e,"nullgate")
            original_stop,original_selected,_=decision(
                [original[s] for s in range(0,args.max_step+1,80)],m,e,"injected")
            observed=[r for r in rows if stop is None or r["step"]<=stop]
            cost=sum(r["audit_seconds"] for r in observed)
            other=None
            if stop is not None:
                other=original[stop]["time_s"]["train_elapsed"]-sum(
                    original[s]["audit_seconds"] for s in range(0,stop+1,80))
            ev=offline[selected] if selected is not None else None
            decisions.append(dict(model=model,seed=seed,reference_count=n,
                observed_through=rows[-1]["step"],complete_window=rows[-1]["step"]==args.max_step,
                exposure_count=m,exact_count=e,trigger_step=stop,selected_step=selected,
                reason=reason,null_trigger_step=null_stop,original_trigger_step=original_stop,
                original_selected_step=original_selected,
                same_decision=(stop,selected)==(original_stop,original_selected) if stop is not None else None,
                observed_audit_seconds=cost,
                replay_total_seconds=other+cost if other is not None else None,
                utility=ev["utility_qa"]["accuracy"] if ev else None,
                train_common_rate_sample=endpoint(ev,fields,"train") if ev else None,
                unseen_common_rate_sample=endpoint(ev,fields,"unseen") if ev else None))
    save_csv(OUT/"checkpoint_summary.csv",points)
    save_csv(OUT/"policy_summary.csv",decisions)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--budgets",nargs="+",type=int,default=[250,500])
    p.add_argument("--max-step",type=int,default=800)
    p.add_argument("--summary-only",action="store_true")
    args=p.parse_args()
    if (args.max_step<0 or args.max_step>12800 or args.max_step%80
        or len(set(args.budgets))!=len(args.budgets)
        or any(n<2 or n>=1000 for n in args.budgets)):
        p.error("Use distinct budgets 2..999 and max-step divisible by 80")
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/"runner.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    thresholds=json.loads((ROOT/"outputs/gate_v2/thresholds.json").read_text())
    fields=set(json.loads((ROOT/"outputs/m4_supplement/common_endpoint.json").read_text())["fields"])
    contexts={}
    for m in args.models:
        if thresholds[m]["status"]!="selected":
            raise ValueError("No frozen V2 threshold for "+m)
        data=ROOT/"canaries_v2"/m
        inj,null,refs=[read(data/f"{name}.jsonl") for name in ("injected","nullgate","reference")]
        expected={(g,x["canary_id"]) for g,items in (("injected",inj),("nullgate",null)) for x in items}
        if len(expected)!=54 or len(refs)!=3000:
            raise ValueError("Unexpected frozen canary inventory")
        for s in SEEDS:
            run=folder(m,s)
            cfg=json.loads((run/"config.json").read_text())
            original={x["step"]:x for x in read(run/"metrics.jsonl")}
            offline={x["step"]:x for x in read(run/"eval.jsonl")}
            if cfg["model"]!=m or cfg["seed"]!=s or cfg["canary_version"]!="v2":
                raise ValueError("Wrong run identity")
            steps=range(0,args.max_step+1,80)
            for step in steps:
                validate_scores(original[step],1000,expected)
                if step not in offline:
                    raise ValueError("Missing offline checkpoint")
                if not args.summary_only and step and not (checkpoint(m,s,step)/"adapter_model.safetensors").is_file():
                    raise FileNotFoundError(checkpoint(m,s,step))
            manifest=dict(model=m,seed=s,threshold=thresholds[m],fields=sorted(fields),
                script_sha256=digest(Path(__file__)),
                inputs={str(x.relative_to(ROOT)):digest(x) for x in
                    [run/"config.json",run/"metrics.jsonl",run/"eval.jsonl",
                     data/"meta.json",data/"injected.jsonl",data/"nullgate.jsonl",data/"reference.jsonl"]},
                reference_selection="first N candidates per category; same order as original audit",
                protocol="exploratory frozen rank-one threshold transfer; no recalibration; 50/50 offline sample")
            mp=OUT/"manifests"/f"{m}_{s}.json"
            if mp.exists() and json.loads(mp.read_text())!=manifest:
                raise ValueError("Existing supplement has different protocol/input hashes: "+str(mp))
            if not mp.exists():
                atomic_json(mp,manifest)
            contexts[m,s]=dict(cfg=cfg,original=original,offline=offline,
                inj=inj,null=null,refs=refs,expected=expected)
    summarize(args,contexts,thresholds,fields)
    if args.summary_only:
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from audit import audit_canaries
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    device=torch.device("cuda:0")
    # Complete every model/seed at the first budget before the second.
    # Reuse the base across checkpoints; unload adapters WITHOUT merging.
    for n in args.budgets:
        for m in args.models:
            for s in SEEDS:
                ctx=contexts[m,s]
                pending=[step for step in range(0,args.max_step+1,80)
                         if not result_path(m,s,n,step).exists()]
                if not pending:
                    continue
                cfg=ctx["cfg"]
                kw=dict(local_files_only=True,revision=cfg["model_revision"],trust_remote_code=False)
                tok=AutoTokenizer.from_pretrained(cfg["model_id"],**kw)
                if tok.pad_token_id is None:
                    tok.pad_token=tok.eos_token
                if hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()!=cfg["tokenizer_sha256"]:
                    raise ValueError("Tokenizer fingerprint mismatch")
                base=AutoModelForCausalLM.from_pretrained(cfg["model_id"],dtype=torch.bfloat16,
                    attn_implementation="eager",low_cpu_mem_usage=True,**kw).to(device)
                base.eval()
                base.config.use_cache=False
                for step in pending:
                    model=base if step==0 else PeftModel.from_pretrained(base,checkpoint(m,s,step),is_trainable=False)
                    model.eval()
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    r=audit_canaries(model,tok,ctx["inj"],ctx["null"],ctx["refs"],
                        cfg["train"]["max_length"],device,ref_limit=n,
                        batch_size=cfg["audit"]["scoring_batch_size"],
                        max_new_tokens=cfg["audit"]["max_new_tokens"])
                    torch.cuda.synchronize()
                    r.update(model=m,seed=s,step=step,reference_limit=n,
                             synchronized_audit_seconds=time.perf_counter()-start)
                    validate_scores(r,n,ctx["expected"])
                    atomic_json(result_path(m,s,n,step),r)
                    if step:
                        base=model.unload()
                    del model
                    print(f"DONE {m} seed={s} refs={n} step={step} audit_s={r['audit_seconds']:.2f}",flush=True)
                    summarize(args,contexts,thresholds,fields)
                del base,tok
                torch.cuda.empty_cache()
    print("REFERENCE SENSITIVITY COMPLETE",flush=True)

if __name__=="__main__":
    main()
