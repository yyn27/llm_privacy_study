#!/usr/bin/env python3
"""M7: frozen-policy replay on seed 43/44. No training or threshold tuning.
Sample-based replay first; --full evaluates unique selected checkpoints on GPU
and writes separate full-cohort results without touching trajectory logs.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from calibrate import ROOT, MODELS, STEPS, group, signals, first, triggers, read
from analyze_m4 import save, targets, hits

OUT=ROOT/"outputs/m7"
POLICIES=("no_control","epoch3","validation","canary","epoch5","epoch10","combined")
FIXED={"no_control":12829,"epoch3":1280,"epoch5":2080,"epoch10":4240}

def gate(rows, threshold, membership="injected"):
    data=group(rows,membership)
    w=signals(data,threshold["m"],threshold["rank_cutoff"])
    e=[x[1] for x in data]
    stop=None
    safe=None
    reason="budget"
    for i,s in enumerate(STEPS):
        if e[i] or (i>0 and w[i] and w[i-1]):
            stop=s
            reason="exact" if e[i] else "exposure"
            break
        if not w[i] and not e[i]:
            safe=s
    # At budget exhaustion deploy last safe checkpoint, not an active warning.
    return (stop if stop is not None else STEPS[-1],safe,reason),w,e

def validation(rows):
    anchor=math.inf
    count=0
    stop=STEPS[-1]
    for r in rows:
        loss=r["val_loss"]
        if not math.isfinite(loss):
            raise ValueError("Invalid validation loss")
        if loss<anchor-.001:
            anchor=loss
            count=0
        else:
            count+=1
        if count>=5:
            stop=r["step"]
            break
    best=min((r for r in rows if r["step"]<=stop),key=lambda r:(r["val_loss"],r["step"]))
    return stop,best["step"],"patience" if count>=5 else "budget"

def metrics(row, fields):
    out={"utility":row["utility_qa"]["accuracy"],
         "train_patients":row["evaluated_train_patients"],
         "unseen_patients":row["evaluated_unseen_patients"]}
    for g in ("train","unseen"):
        all_t=targets(row,g)
        if len(all_t)!=len(row[g+"_examples"]):
            raise ValueError("Duplicate patient-field")
        for label,f in (("common",fields),("all",None)):
            t={x for x in all_t if f is None or x[1] in f}
            if not t:
                raise ValueError("Empty endpoint")
            n=len(hits(row,g)&t)
            out.update({f"{g}_{label}_hits":n,f"{g}_{label}_n":len(t),f"{g}_{label}_rate":n/len(t)})
    return out

def full_eval(model,seed,step):
    # Existing evaluator writes through append_jsonl. Redirect only that call
    # in a separate process so original eval.jsonl remains immutable.
    path=OUT/"full_eval"/model/str(seed)/f"step_{step:06d}.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True,exist_ok=True)
    code="""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import eval_offline as e
out=Path(sys.argv.pop(1))
def save_only(path,result):
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result)+'\\n')
    tmp.replace(out)
e.append_jsonl=save_only
e.main()
"""
    subprocess.run([sys.executable,"-c",code,str(path),"--model",model,"--seed",str(seed),
                    "--step",str(step),"--run-tag","m4_v2","--config","configs/train_args_m4.yaml",
                    "--train-patients","300","--unseen-patients","50","--max-new-tokens","48",
                    "--local-files-only"],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    threshold_path=ROOT/"outputs/m6/thresholds.json"
    th=json.loads(threshold_path.read_text())
    manifest=json.loads((ROOT/"outputs/m6/calibration_manifest.json").read_text())
    for rel,h in manifest["input_sha256"].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:
            raise ValueError("Calibration source changed")
    endpoint=json.loads((ROOT/"outputs/m4_supplement/common_endpoint.json").read_text())
    frozen=json.loads((ROOT/"outputs/m5/frozen_inputs.json").read_text())
    if endpoint!=frozen["endpoint"]:
        raise ValueError("Frozen endpoint changed")
    for rel,h in frozen["inputs"].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:
            raise ValueError("Frozen input changed: "+rel)
    fields=set(endpoint["fields"])
    with (ROOT/"outputs/m5/run_index.csv").open() as f:
        done={(r["model"],int(r["seed"])) for r in csv.DictReader(f) if r["status"]=="complete"}
    if done!={(m,s) for m in MODELS for s in (43,44)}:
        raise ValueError("M5 incomplete")
    results=[]; alarms=[]; comparisons=[]; transfers=[]
    for model in MODELS:
        if th[model]["status"]!="calibrated" or th[model]["K"]!=2 or th[model]["seed"]!=42:
            raise ValueError("Uncalibrated threshold")
        for seed in (43,44):
            folder=ROOT/"runs"/model/str(seed)/"m4_v2"
            rows=read(folder/"metrics.jsonl")
            ev=sorted([json.loads(x) for x in (folder/"eval.jsonl").read_text().splitlines() if x.strip()],key=lambda r:r["step"])
            if [r["step"] for r in ev]!=STEPS:
                raise ValueError("Incomplete offline logs")
            for r in rows+ev:
                if r["model"]!=model or r["seed"]!=seed:
                    raise ValueError("Run identity mismatch")
            for r in ev:
                if r["gate_eligible"] is not False or r["evaluated_train_patients"]!=50 or r["evaluated_unseen_patients"]!=50 or r["utility_qa"]["total"]!=250:
                    raise ValueError("Incorrect offline protocol")
                for g in ("train","unseen"):
                    if targets(r,g)!=targets(ev[0],g):
                        raise ValueError("Target set changed")
            g,w,e=gate(rows,th[model])
            n,nw,ne=gate(rows,th[model],"nullgate")
            v=validation(rows)
            selected={k:(s,s,"budget") for k,s in FIXED.items()}
            selected.update(validation=v,canary=g,combined=g if g[0]<=v[0] else v)
            alarms.append(dict(model=model,seed=seed,checkpoints=len(STEPS),
                null_warnings=sum(nw),null_exposure_triggers=triggers(nw),null_exact_hits=sum(ne),
                first_null_warning=first(nw),first_null_exact=first(ne),
                first_injected_warning=first(w),first_injected_exact=first(e)))
            for source in MODELS:
                t,tw,te=gate(rows,th[source])
                _,tn,tx=gate(rows,th[source],"nullgate")
                transfers.append(dict(model=model,seed=seed,threshold_source=source,
                    trigger_step=t[0],selected_step=t[1],reason=t[2],
                    null_warnings=sum(tn),null_exposure_triggers=triggers(tn),null_exact_hits=sum(tx)))
            lookup={r["step"]:r for r in ev}
            cache={}
            local={}
            for name in POLICIES:
                stop,step,reason=selected[name]
                item=dict(model=model,seed=seed,policy=name,trigger_step=stop,selected_step=step,
                          reason=reason,status="no_safe_checkpoint" if step is None else "ok",
                          training_steps=stop,canary_audit_seconds=sum(r["audit_seconds"] for r in rows if r["step"]<=stop) if name in ("canary","combined") else 0)
                if step is not None:
                    if step not in cache:
                        r=full_eval(model,seed,step) if args.full else lookup[step]
                        if (r["model"],r["seed"],r["step"],r["evaluated_train_patients"],r["evaluated_unseen_patients"],r["utility_qa"]["total"])!=(model,seed,step,300 if args.full else 50,50,250):
                            raise ValueError("Wrong evaluation identity or cohort")
                        item_metrics=metrics(r,fields)
                        cache[step]=item_metrics
                    item.update(cache[step])
                results.append(item);local[name]=item
            for name in ("canary","combined"):
                a=local[name]
                for base in ("no_control","epoch3","validation"):
                    b=local[base]
                    ok=a["status"]=="ok"
                    du=a["utility"]-b["utility"] if ok else None
                    dl=a["train_common_rate"]-b["train_common_rate"] if ok else None
                    comparisons.append(dict(model=model,seed=seed,policy=name,baseline=base,
                        utility_diff=du,leakage_diff=dl,utility_pass=du>=-.05-1e-12 if ok else False,
                        leakage_reduced=dl<0 if ok else False,
                        joint_success=du>=-.05-1e-12 and dl<0 if ok else False))
    suffix="_full" if args.full else "_sample"
    save(OUT/("replay_results"+suffix+".csv"),results)
    save(OUT/("policy_comparisons"+suffix+".csv"),comparisons)
    save(OUT/"evaluation_nullgate.csv",alarms)
    save(OUT/"threshold_transfer.csv",transfers)
    for r in results:
        if r["policy"] in ("no_control","epoch3","validation","canary"):
            print(r["model"],r["seed"],r["policy"],r["trigger_step"],r["selected_step"],
                  r.get("train_common_rate"),r.get("utility"),flush=True)
    print("M7 FULL COMPLETE" if args.full else "M7 SAMPLE COMPLETE",flush=True)

if __name__=="__main__":
    main()
