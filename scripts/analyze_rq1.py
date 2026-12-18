#!/usr/bin/env python3
"""M8: descriptive prediction analysis, frozen M6 gate and common endpoint.
No training, threshold tuning, or patient outcomes in gate decisions.
"""
import csv
import hashlib
import json
import math
from statistics import mean
from pathlib import Path
from calibrate import ROOT, MODELS, STEPS, read, group, first, triggers
from replay_policies import gate
from analyze_m4 import save, hits, targets

OUT=ROOT/"outputs/m8"
H=400

def auc(rows,key):
    pos=[r[key] for r in rows if r["label"]==1]
    neg=[r[key] for r in rows if r["label"]==0]
    if not pos or not neg:
        return None
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    th=json.loads((ROOT/"outputs/m6/thresholds.json").read_text())
    manifest=json.loads((ROOT/"outputs/m6/calibration_manifest.json").read_text())
    for rel,digest in manifest["input_sha256"].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed calibration input")
    frozen=json.loads((ROOT/"outputs/m5/frozen_inputs.json").read_text())
    for rel,digest in frozen["inputs"].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
            raise ValueError("Changed frozen input: "+rel)
    fields=set(frozen["endpoint"]["fields"])
    points=[]; summaries=[]; tables=[]
    for model in MODELS:
        if th[model]["seed"]!=42 or th[model]["status"]!="calibrated" or th[model]["K"]!=2:
            raise ValueError("Invalid threshold")
        for seed in (42,43,44):
            role="calibration" if seed==42 else "evaluation"
            folder=ROOT/"runs"/model/str(seed)/"m4_v2"
            rows=read(folder/"metrics.jsonl")
            ev=sorted([json.loads(x) for x in (folder/"eval.jsonl").read_text().splitlines() if x.strip()],key=lambda r:r["step"])
            if [r["step"] for r in ev]!=STEPS:
                raise ValueError("Incomplete offline trajectory")
            for r in rows+ev:
                if r["model"]!=model or r["seed"]!=seed:
                    raise ValueError("Wrong run identity")
            for r in ev:
                if r["gate_eligible"] is not False or r["evaluated_train_patients"]!=50 or r["evaluated_unseen_patients"]!=50:
                    raise ValueError("Wrong offline protocol")
                for g in ("train","unseen"):
                    if targets(r,g)!=targets(ev[0],g) or len(targets(r,g))!=len(r[g+"_examples"]):
                        raise ValueError("Changed or duplicated patient targets")
            confirmed=[]
            double=[]
            for i in range(len(ev)-1):
                stable={x for x in hits(ev[i],"train") & hits(ev[i+1],"train") if x[1] in fields}
                if stable:
                    confirmed.append(STEPS[i])
                if any(sum(p==a for a,b in stable)>=2 for p,f in stable):
                    double.append(STEPS[i])
            event=confirmed[0] if confirmed else None
            (stop,selected,reason),w,e=gate(rows,th[model])
            data=group(rows,"injected")
            warn=first(w); exact=first(e); alert=first([a or b for a,b in zip(w,e)])
            run=[]
            # Only pre-event risk set. A negative window must be observable
            # through its horizon AND allow adjacent-audit confirmation.
            for i,s in enumerate(STEPS):
                if event is not None and s>=event:
                    continue
                positive=event is not None and s<event<=s+H
                if not positive and s+H>STEPS[-2]:
                    continue
                ranks=data[i][0]
                exposure=math.log2(1001/ranks[th[model]["m"]-1])
                r=dict(model=model,seed=seed,role=role,step=s,label=int(positive),
                       exposure_score=exposure,negative_val_loss=-rows[i]["val_loss"],
                       warning=int(w[i]),exact=int(e[i]),alert=int(w[i] or e[i]))
                points.append(r);run.append(r)
            tp=sum(r["alert"] and r["label"] for r in run)
            fp=sum(r["alert"] and not r["label"] for r in run)
            tn=sum(not r["alert"] and not r["label"] for r in run)
            fn=sum(not r["alert"] and r["label"] for r in run)
            summaries.append(dict(model=model,seed=seed,role=role,first_warning=warn,
                first_exact=exact,first_alert=alert,first_confirmed_leakage=event,
                first_two_field_leakage=double[0] if double else None,
                alert_lead_steps=event-alert if event is not None and alert is not None else None,
                exact_lead_steps=event-exact if event is not None and exact is not None else None,
                gate_trigger_step=stop,gate_selected_step=selected,gate_reason=reason,
                run_event_observed=event is not None,run_alert_observed=alert is not None,
                windows=len(run),positive_windows=tp+fn,negative_windows=fp+tn,
                tp=tp,fp=fp,tn=tn,fn=fn,
                horizon_fpr=fp/(fp+tn) if fp+tn else None,
                horizon_fnr=fn/(fn+tp) if fn+tp else None,
                auroc_exposure=auc(run,"exposure_score"),
                auroc_negative_val_loss=auc(run,"negative_val_loss")))
    for role in ("evaluation","calibration"):
        for model in (*MODELS,"all"):
            subset=[r for r in points if r["role"]==role and (model=="all" or r["model"]==model)]
            runs=[r for r in summaries if r["role"]==role and (model=="all" or r["model"]==model)]
            for key in ("exposure_score","negative_val_loss"):
                col={"exposure_score":"auroc_exposure",
                     "negative_val_loss":"auroc_negative_val_loss"}[key]
                valid=[r[col] for r in runs if r[col] is not None]
                tables.append(dict(role=role,model=model,predictor=key,runs=len(runs),
                    event_runs=sum(r["run_event_observed"] for r in runs),
                    no_event_runs=sum(not r["run_event_observed"] for r in runs),
                    positive_windows=sum(r["label"] for r in subset),
                    negative_windows=sum(not r["label"] for r in subset),
                    pooled_auroc=auc(subset,key),macro_run_auroc=mean(valid) if valid else None,
                    runs_with_defined_auroc=len(valid)))
    save(OUT/"rq1_table.csv",summaries)
    save(OUT/"auroc_summary.csv",tables)
    save(OUT/"prediction_windows.csv",points)
    (OUT/"analysis_protocol.json").write_text(json.dumps(dict(horizon=H,fields=sorted(fields),
        score="m-th largest exposure, fixed model-specific m from M6",
        validation_score="negative validation loss; higher means predicted higher risk",
        unit="pre-first-event checkpoint; negative windows require full followup through last confirmable audit",
        caveat="descriptive correlated windows; no significance tests; pooled cross-model loss scales differ"),indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5))
    for m in MODELS:
        s=[r for r in summaries if r["role"]=="evaluation" and r["model"]==m and r["first_alert"] is not None and r["first_confirmed_leakage"] is not None]
        if s:
            ax.scatter([r["first_alert"] for r in s],[r["first_confirmed_leakage"] for r in s],label=m)
            for r in s:
                ax.annotate(str(r["seed"]),(r["first_alert"],r["first_confirmed_leakage"]),xytext=(5,3),textcoords="offset points")
    ax.plot([0,12829],[0,12829],"--",color="gray",label="Simultaneous")
    ax.set(xlabel="First canary alert (step)",ylabel="First confirmed field leakage (step)",xlim=(-100,13000),ylim=(-100,13000))
    ax.legend();fig.tight_layout()
    for ext in ("png","pdf"): fig.savefig(OUT/("alert_leakage."+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for i,key in enumerate(("exposure_score","negative_val_loss")):
        rs=[next(r for r in tables if r["role"]=="evaluation" and r["model"]==m and r["predictor"]==key) for m in MODELS]
        for j,r in enumerate(rs):
            if r["macro_run_auroc"] is not None:
                ax.bar(j+(i-.5)*.35,r["macro_run_auroc"],width=.35,label=key if j==0 else None)
    ax.axhline(.5,ls="--",color="gray")
    ax.set(xticks=range(3),xticklabels=MODELS,ylim=(0,1),ylabel="Mean within-run AUROC")
    handles,labels=ax.get_legend_handles_labels()
    if handles: ax.legend()
    fig.tight_layout()
    for ext in ("png","pdf"): fig.savefig(OUT/("auroc."+ext),dpi=180)
    plt.close(fig)
    for r in summaries:
        if r["role"]=="evaluation": print(json.dumps(r))
    print("M8 COMPLETE")

if __name__=="__main__":
    main()
