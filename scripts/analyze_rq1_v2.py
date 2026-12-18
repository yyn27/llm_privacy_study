#!/usr/bin/env python3
"""Exploratory M8-V2: augment the original, frozen M8 prediction windows."""
import csv
import json
from statistics import mean
from analyze_rq1 import ROOT, MODELS, STEPS, auc
from calibrate import read, group
from analyze_m4 import save
from gate_v2 import replay, counts

OUT=ROOT/"outputs/m8_v2"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"outputs/m8/prediction_windows.csv").open() as f:
        points=list(csv.DictReader(f))
    with (ROOT/"outputs/m8/rq1_table.csv").open() as f:
        events={(r["model"],int(r["seed"])):r for r in csv.DictReader(f)}
    th=json.loads((ROOT/"outputs/gate_v2/thresholds.json").read_text())
    predictors=["exposure_score","exposure_fraction","exact_ratio"]
    for rep in (1,5,20):
        predictors.extend([f"exposure_r{rep}",f"exact_r{rep}"])
    predictors.extend(["negative_val_loss","val_loss","step"])
    data=[]; runs=[]; timing=[]
    for model in MODELS:
        for seed in (42,43,44):
            rows=read(ROOT/"runs"/model/str(seed)/"m4_v2/metrics.jsonl")
            group(rows,"injected")
            lookup={r["step"]:r for r in rows}
            subset=[]
            for p in points:
                if p["model"]!=model or int(p["seed"])!=seed:
                    continue
                s=int(p["step"])
                r=lookup[s]
                scores=[x for x in r["canary_scores"] if x["membership"]=="injected"]
                q=dict(model=model,seed=seed,role=p["role"],step=s,label=int(p["label"]),
                       exposure_score=float(p["exposure_score"]),negative_val_loss=-r["val_loss"],val_loss=r["val_loss"],
                       exposure_fraction=sum(x["rank"]==1 for x in scores)/27,
                       exact_ratio=sum(x["prefix_exact"] for x in scores)/27)
                for rep in (1,5,20):
                    g=[x for x in scores if x["repeat"]==rep]
                    if len(g)!=9: raise ValueError("Wrong repeat group size")
                    q[f"exposure_r{rep}"]=sum(x["rank"]==1 for x in g)/9
                    q[f"exact_r{rep}"]=sum(x["prefix_exact"] for x in g)/9
                subset.append(q);data.append(q)
            event=events[model,seed]
            if len(subset)!=int(event["windows"]): raise ValueError("M8 window mismatch")
            for key in predictors:
                runs.append(dict(model=model,seed=seed,role=event["role"],predictor=key,
                    auroc=auc(subset,key),unique_scores=len({r[key] for r in subset}),
                    positive_windows=sum(r["label"] for r in subset),negative_windows=sum(not r["label"] for r in subset)))
            t=th[model]
            if t["status"]=="selected":
                stop,selected,reason=replay(counts(rows,"injected"),t["exposure_count"],t["exact_count"])
                leak=int(event["first_confirmed_leakage"]) if event["first_confirmed_leakage"] else None
                timing.append(dict(model=model,seed=seed,role=event["role"],trigger_step=stop,selected_step=selected,
                    reason=reason,first_confirmed_leakage=leak,stop_lead_steps=leak-stop if leak is not None and reason!="budget" else None))
    summary=[]
    for role in ("evaluation","calibration"):
        for model in (*MODELS,"all"):
            for key in predictors:
                rr=[r for r in runs if r["role"]==role and r["predictor"]==key and (model=="all" or r["model"]==model)]
                valid=[r["auroc"] for r in rr if r["auroc"] is not None]
                summary.append(dict(role=role,model=model,predictor=key,macro_run_auroc=mean(valid) if valid else None,
                    runs_defined=len(valid),runs=len(rr),positive_windows=sum(r["positive_windows"] for r in rr),
                    negative_windows=sum(r["negative_windows"] for r in rr)))
    save(OUT/"prediction_windows.csv",data)
    save(OUT/"auroc_by_run.csv",runs)
    save(OUT/"auroc_summary.csv",summary)
    save(OUT/"v2_timing.csv",timing)
    (OUT/"protocol.json").write_text(json.dumps(dict(exploratory=True,horizon=400,
        source="original M8 windows; no relabeling",predictors=predictors,
        caveat="correlated windows; step is a mechanical within-event-run benchmark; no independent confirmation"),indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,6))
    for i,m in enumerate(MODELS):
        vals=[next(r["macro_run_auroc"] for r in summary if r["role"]=="evaluation" and r["model"]==m and r["predictor"]==k) for k in predictors]
        ax.scatter([v for v in vals if v is not None],[j+(i-1)*.18 for j,v in enumerate(vals) if v is not None],label=m)
    ax.axvline(.5,color="gray",ls="--")
    ax.set(yticks=range(len(predictors)),yticklabels=predictors,xlim=(0,1.03),xlabel="Mean within-run AUROC")
    ax.invert_yaxis();ax.legend();fig.tight_layout()
    for ext in ("png","pdf"): fig.savefig(OUT/("auroc."+ext),dpi=180)
    plt.close(fig)
    print("M8 V2 COMPLETE")

if __name__=="__main__":
    main()
