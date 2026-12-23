#!/usr/bin/env python3
"""M10 independent decision verification from exported M9 audit logs and frozen thresholds."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/m10"

def read(p):
    return json.loads(p.read_text())

def gate(rows,m,e):
    safe=None
    previous=False
    for r in rows:
        warn=r["exposure_count"]>=m
        exact=r["exact_count"]>=e
        if exact or (previous and warn):
            return (r["step"],safe,"exact" if exact else "exposure")
        if not warn and not exact:
            safe=r["step"]
        previous=warn
    return (rows[-1]["step"],safe,"budget")

def validation(rows):
    anchor=math.inf
    stale=0
    observed=[]
    for r in rows:
        loss=r["val_loss"]
        if not math.isfinite(loss):
            raise ValueError("Nonfinite loss")
        observed.append(r)
        if loss<anchor-.001:
            anchor=loss
            stale=0
        else:
            stale+=1
        if stale==5:
            break
    best=min(observed,key=lambda r:(r["val_loss"],r["step"]))
    return observed[-1]["step"],best["step"],"patience" if stale==5 else "budget"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    v2path=ROOT/"outputs/gate_v2/thresholds.json"
    v2=read(v2path)
    v1=read(ROOT/"outputs/m6/thresholds.json")
    digest=hashlib.sha256(v2path.read_bytes()).hexdigest()
    results=[]
    transfers=[]
    for m in ("gemma","llama","qwen"):
        for seed in (43,44):
            a=read(ROOT/"outputs/m9/audit_preview"/m/str(seed)/"audit_log.json")
            if (a["model"],a["seed"],a["threshold"],a["threshold_sha256"])!=(m,seed,v2[m],digest):
                raise ValueError("Audit identity or threshold mismatch")
            rows=a["checkpoints"]
            if [r["step"] for r in rows]!=list(range(0,12829,80))+[12829]:
                raise ValueError("Audit checkpoint sequence mismatch")
            if any(not isinstance(r[k],int) or not 0<=r[k]<=27 for r in rows for k in ("exposure_count","exact_count","null_exposure_count","null_exact_count")):
                raise ValueError("Invalid audit counts")
            t=v2[m]
            if v1[m]["rank_cutoff"]!=1 or v1[m]["K"]!=2:
                raise ValueError("Unsupported V1 threshold")
            decisions={"no_control":(12829,12829,"baseline"),"epoch3":(1280,1280,"baseline"),
                "validation":validation(rows),"gate_v1":gate(rows,v1[m]["m"],1),
                "gate_v2":gate(rows,t["exposure_count"],t["exact_count"]) if t["status"]=="selected" else (None,None,"no_feasible_candidate")}
            for policy,actual in decisions.items():
                expected=a["decisions"][policy]
                want=(expected["trigger_step"],expected["selected_step"],expected["reason"])
                results.append(dict(model=m,seed=seed,policy=policy,trigger_step=actual[0],selected_step=actual[1],reason=actual[2],passed=actual==want))
            null=[dict(step=r["step"],exposure_count=r["null_exposure_count"],exact_count=r["null_exact_count"]) for r in rows]
            for source,t in v2.items():
                if t["status"]!="selected":
                    transfers.append(dict(model=m,seed=seed,threshold_source=source,status="unavailable"))
                    continue
                stop,step,reason=gate(rows,t["exposure_count"],t["exact_count"])
                ns,nstep,nreason=gate(null,t["exposure_count"],t["exact_count"])
                transfers.append(dict(model=m,seed=seed,threshold_source=source,status="ok",trigger_step=stop,selected_step=step,reason=reason,null_trigger_step=ns if nreason!="budget" else None,null_reason=nreason))
    for name,data in (("verification.csv",results),("threshold_transfer_v2.csv",transfers)):
        with (OUT/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    n=sum(r["passed"] for r in results)
    print(f"M10 verification: {n}/{len(results)} PASS")
    if n!=len(results):
        raise SystemExit("M10 FAILED")
    print("M10 COMPLETE")

if __name__=="__main__":
    main()
