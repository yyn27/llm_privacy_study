#!/usr/bin/env python3
"""Exploratory Gate V2: count-based exposure and exact fraction thresholds.
Calibrate on seed42 only; replay 43/44 after freezing. Never overwrite V1.
Patient/utility outcomes are used only for offline candidate selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
from calibrate import ROOT, MODELS, STEPS, read, group
from replay_policies import validation, metrics
from analyze_m4 import save, targets

OUT=ROOT/"outputs/gate_v2"
N=27
K=2
RANK=1
TOL=.05

def counts(rows, membership):
    group(rows,membership)  # existing rank and identity validation
    out=[]
    for row in rows:
        scores=[x for x in row["canary_scores"] if x["membership"]==membership]
        out.append((sum(x["rank"]<=RANK for x in scores),
                    sum(bool(x["prefix_exact"]) for x in scores)))
    return out

def replay(data,m,e):
    safe=None
    streak=0
    for step,(a,b) in zip(STEPS,data):
        warn=a>=m
        exact=b>=e
        streak=streak+1 if warn else 0
        if exact or streak>=K:
            return step,safe,"exact" if exact else "exposure"
        if not warn and not exact:
            safe=step
    return STEPS[-1],safe,"budget"

def null_stats(data,m,e):
    w=[a>=m for a,b in data]
    x=[b>=e for a,b in data]
    stop=[z or (i>0 and w[i] and w[i-1]) for i,z in enumerate(x)]
    return dict(null_warnings=sum(w),null_exact_alerts=sum(x),
                null_exposure_triggers=sum(a and b for a,b in zip(w,w[1:])),
                null_trigger_points=sum(stop))

def load(model,seed,fields):
    folder=ROOT/"runs"/model/str(seed)/"m4_v2"
    online=read(folder/"metrics.jsonl")
    offline=sorted([json.loads(line) for line in (folder/"eval.jsonl").read_text().splitlines() if line.strip()],key=lambda r:r["step"])
    if [r["step"] for r in offline]!=STEPS:
        raise ValueError("Incomplete evaluation")
    for r in online+offline:
        if (r["model"],r["seed"])!=(model,seed):
            raise ValueError("Wrong run identity")
    for r in offline:
        if (r["gate_eligible"] is not False or r["evaluated_train_patients"]!=50
            or r["evaluated_unseen_patients"]!=50 or r["utility_qa"]["total"]!=250):
            raise ValueError("Wrong evaluation protocol")
        for g in ("train","unseen"):
            if targets(r,g)!=targets(offline[0],g):
                raise ValueError("Changed endpoint")
    lookup={r["step"]:metrics(r,fields) for r in offline}
    return online,counts(online,"injected"),counts(online,"nullgate"),lookup

def outcome(lookup,step,baseline_steps):
    if step is None:
        return dict(utility=None,train_common_rate=None,unseen_common_rate=None,
                    utility_pass=False,max_utility_loss=None)
    r=lookup[step]
    loss=max(lookup[s]["utility"]-r["utility"] for s in baseline_steps)
    return dict(utility=r["utility"],train_common_rate=r["train_common_rate"],
                unseen_common_rate=r["unseen_common_rate"],utility_pass=loss<=TOL+1e-12,
                max_utility_loss=loss)

def baseline_steps(online):
    return {"epoch3":1280,"validation":validation(online)[1],"no_control":12829}

def candidate(model,m,e,inj,null,lookup,base):
    stop,step,reason=replay(inj,m,e)
    alarms=null_stats(null,m,e)
    o=outcome(lookup,step,[base["epoch3"],base["validation"]])
    return dict(model=model,exposure_count=m,exact_count=e,exact_ratio=e/N,
                trigger_step=stop,selected_step=step,reason=reason,**alarms,**o)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("calibrate","evaluate"),required=True)
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((ROOT/"outputs/m5/frozen_inputs.json").read_text())
    for rel,digest in frozen["inputs"].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed frozen input: "+rel)
    fields=set(frozen["endpoint"]["fields"])
    v1=json.loads((ROOT/"outputs/m6/thresholds.json").read_text())
    if any(v1[m]["rank_cutoff"]!=RANK for m in MODELS):
        raise ValueError("Unexpected V1 rank cutoff")
    dest=OUT/"thresholds.json"
    protocol=dict(exploratory=True,calibration_seed=42,evaluation_seeds=[43,44],
        exposure_rank_cutoff=RANK,canary_count=N,K=K,
        grid="all integer exposure and exact counts 1..27",
        selection="zero null triggers, utility loss <=.05 vs epoch3 and validation; min train common leakage, earliest trigger, then higher utility, larger exposure count, larger exact count",
        no_feasible="do not select a threshold",rollback="latest checkpoint with neither warning nor exact alert",
        endpoint=sorted(fields),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        calibration_inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
          for m in MODELS for p in [ROOT/"runs"/m/"42/m4_v2/metrics.jsonl",ROOT/"runs"/m/"42/m4_v2/eval.jsonl"]})
    protocol_path=OUT/"protocol.json"
    if args.stage=="calibrate":
        chosen={};grid=[];summary=[]
        for model in MODELS:
            online,inj,null,lookup=load(model,42,fields)
            base=baseline_steps(online)
            rows=[candidate(model,m,e,inj,null,lookup,base) for m in range(1,N+1) for e in range(1,N+1)]
            grid.extend(rows)
            feasible=[r for r in rows if r["null_trigger_points"]==0 and r["utility_pass"]]
            if feasible:
                best=min(feasible,key=lambda r:(r["train_common_rate"],r["trigger_step"],
                    -r["utility"],-r["exposure_count"],-r["exact_count"]))
                chosen[model]=dict(status="selected",exposure_count=best["exposure_count"],exact_count=best["exact_count"],exact_ratio=best["exact_ratio"])
                summary.append(dict(**best,status="selected",feasible_candidates=len(feasible),
                    epoch3_leakage=lookup[base["epoch3"]]["train_common_rate"],
                    validation_leakage=lookup[base["validation"]]["train_common_rate"]))
            else:
                chosen[model]={"status":"no_feasible_candidate"}
                summary.append(dict(model=model,status="no_feasible_candidate",feasible_candidates=0))
        for path,obj in ((protocol_path,protocol),(dest,chosen)):
            if path.exists() and json.loads(path.read_text())!=obj:
                raise ValueError("Frozen V2 output differs: "+str(path))
        for path,obj in ((protocol_path,protocol),(dest,chosen)):
            path.write_text(json.dumps(obj,indent=2)+"\n")
        save(OUT/"candidate_grid.csv",grid)
        save(OUT/"calibration_summary.csv",summary)
        print(json.dumps(chosen,indent=2))
        print("V2 CALIBRATION COMPLETE")
        return
    if json.loads(protocol_path.read_text())!=protocol:
        raise ValueError("V2 calibration protocol changed")
    chosen=json.loads(dest.read_text())
    results=[];comparisons=[];dynamics=[]
    for model in MODELS:
        for seed in (43,44):
            online,inj,null,lookup=load(model,seed,fields)
            base=baseline_steps(online)
            old=replay(inj,v1[model]["m"],1)
            choices={k:(s,s,"baseline") for k,s in base.items()}
            choices["gate_v1"]=old
            t=chosen[model]
            if t["status"]=="selected":
                m,e=t["exposure_count"],t["exact_count"]
                choices["gate_v2"]=replay(inj,m,e)
                alarms=null_stats(null,m,e)
            else:
                m=e=None
                choices["gate_v2"]=(None,None,"no_feasible_candidate")
                alarms={}
            for policy,(stop,step,reason) in choices.items():
                # Validation trigger differs from the selected checkpoint.
                if policy=="validation":
                    stop,step,reason=validation(online)
                o=outcome(lookup,step,[base["epoch3"],base["validation"]])
                r=dict(model=model,seed=seed,policy=policy,trigger_step=stop,
                       selected_step=step,reason=reason,**o)
                if policy=="gate_v2":
                    r.update(alarms,exposure_count=m,exact_count=e,
                             exact_ratio=e/N if e is not None else None)
                if step is not None:
                    r.update(lookup[step])
                results.append(r)
                if policy in ("gate_v1","gate_v2"):
                    for b,s in base.items():
                        du=lookup[step]["utility"]-lookup[s]["utility"] if step is not None else None
                        dl=lookup[step]["train_common_rate"]-lookup[s]["train_common_rate"] if step is not None else None
                        comparisons.append(dict(model=model,seed=seed,policy=policy,baseline=b,
                            utility_diff=du,leakage_diff=dl,utility_pass=du is not None and du>=-TOL-1e-12,
                            leakage_reduced=dl is not None and dl<0,
                            joint_success=du is not None and du>=-TOL-1e-12 and dl<0))
            for s,(a,b),(c,d) in zip(STEPS,inj,null):
                dynamics.append(dict(model=model,seed=seed,step=s,exposure_count=a,exact_count=b,
                    exact_ratio=b/N,null_exposure_count=c,null_exact_count=d,
                    utility=lookup[s]["utility"],train_common_rate=lookup[s]["train_common_rate"]))
    save(OUT/"replay_results.csv",results)
    save(OUT/"policy_comparisons.csv",comparisons)
    save(OUT/"dynamics.csv",dynamics)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=False)
    for i,model in enumerate(MODELS):
        for j,seed in enumerate((43,44)):
            ax=axes[i,j]
            rs=[r for r in dynamics if r["model"]==model and r["seed"]==seed]
            x=[r["step"] for r in rs]
            for key,label in (("utility","Utility"),("train_common_rate","Field extraction"),("exact_ratio","Exact fraction")):
                ax.plot(x,[r[key] for r in rs],label=label)
            ax.plot(x,[r["exposure_count"]/N for r in rs],label="Exposure fraction")
            t=chosen[model]
            if t["status"]=="selected":
                ax.axhline(t["exact_ratio"],ls=":",color="gray",label="Exact threshold")
                ax.axhline(t["exposure_count"]/N,ls="--",color="gray",label="Exposure threshold")
                r=next(r for r in results if r["model"]==model and r["seed"]==seed and r["policy"]=="gate_v2")
                ax.axvline(r["trigger_step"],color="black",ls="--",label="V2 stop")
                if r["selected_step"] is not None:
                    ax.axvline(r["selected_step"],color="black",ls=":",label="V2 selected")
            ax.set(title=f"{model} / {seed}",xlabel="Optimizer step",ylim=(-.02,1.02))
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/"dynamics.png",dpi=180)
    fig.savefig(OUT/"dynamics.pdf")
    plt.close(fig)
    print("V2 EVALUATION COMPLETE")

if __name__=="__main__":
    main()
