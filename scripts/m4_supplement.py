#!/usr/bin/env python3
"""Calibration-only common endpoint and additional M4 figures."""
import json
from pathlib import Path
from collections import Counter
from analyze_m4 import ROOT, MODELS, read, analyze, save, hits, targets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT/"outputs/m4_supplement"
FIELDS = {"ssn","drivers","passport","birthdate","address","zip"}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logs = {m:read(ROOT/"runs"/m/"42/m4_v2/eval.jsonl",m) for m in MODELS}
    excluded = {f for rows in logs.values() for r in rows for _,f in hits(r,"unseen")}
    common = FIELDS-excluded
    if not common:
        raise ValueError("No common endpoint")
    freeze = {"calibration_seed":42,"fields":sorted(common),"excluded":sorted(excluded),
              "rule":"Union of field types with any normalized unseen hit in seed42 only",
              "evaluation_seeds":[43,44]}
    path=OUT/"common_endpoint.json"
    if path.exists() and json.loads(path.read_text()) != freeze:
        raise ValueError("Common endpoint already frozen with different contents")
    path.write_text(json.dumps(freeze,indent=2)+"\n")
    data, summaries = {}, []
    for m in MODELS:
        rows, _, summary = analyze(m,ROOT/"runs")
        e=logs[m]
        confirmed=[]; double=[]
        for i,(d,b) in enumerate(zip(rows,e)):
            for group in ("train","unseen"):
                t={x for x in targets(b,group) if x[1] in common}
                h=hits(b,group)&t
                if not t: raise ValueError("Empty common endpoint")
                d[group+"_common_n"]=len(t)
                d[group+"_common_hits"]=len(h)
                d[group+"_common_rate"]=len(h)/len(t)
            h={x for x in hits(b,"train") if x[1] in common}
            stable=h & hits(e[i+1],"train") if i+1<len(e) else set()
            d["common_confirmed_hits"]=len(stable) if i+1<len(e) else None
            if stable: confirmed.append(d["step"])
            if any(n>=2 for n in Counter(p for p,f in stable).values()): double.append(d["step"])
        c=summary["first_canary_exact"]; l=confirmed[0] if confirmed else None
        summary.update(common_fields=";".join(sorted(common)), common_n=rows[0]["train_common_n"],
            common_first_event=l,common_first_two=double[0] if double else None,
            common_lead_steps=l-c if l is not None and c is not None else None)
        for name,step in (("redline",c),("val_best",summary["best_val_step"]),("common_event",l),("epoch3",1280),("final",12829)):
            d=next((d for d in rows if d["step"]==step),None)
            for key in ("utility","train_common_rate","unseen_common_rate"):
                summary[name+"_"+key]=d[key] if d else None
        data[m]=rows; summaries.append(summary)
    save(OUT/"common_endpoint_summary.csv",summaries)
    save(OUT/"common_endpoint_dynamics.csv",[d for rows in data.values() for d in rows])
    def finish(fig,name):
        fig.tight_layout()
        for ext in ("png","pdf"): fig.savefig(OUT/(name+"."+ext),dpi=180)
        plt.close(fig)
    panels=[("Validation loss",["val_loss"]),("Injected exposure (bits)",[f"injected_r{r}_exposure" for r in (1,5,20)]),
            ("Injected exact rate",[f"injected_r{r}_exact" for r in (1,5,20)]),
            ("Common field extraction",["train_common_rate","unseen_common_rate"]),("Utility QA",["utility"])]
    for limit in (1500,5000):
        fig,axs=plt.subplots(len(panels),3,figsize=(15,14),sharex=True)
        for j,(m,s) in enumerate(zip(MODELS,summaries)):
            rows=data[m]
            for i,(label,keys) in enumerate(panels):
                ax=axs[i,j]
                for k in keys: ax.plot([d["step"] for d in rows],[d[k] for d in rows],label=k)
                for key,color,name in (("first_canary_exact","tab:green","Canary exact"),("best_val_step","tab:gray","Val minimum"),("common_first_event","tab:red","Confirmed field")):
                    step=s[key]
                    if step is not None and step<=limit: ax.axvline(step,color=color,ls="--",lw=.9,label=name)
                ax.axvline(1280,color="black",ls=":",lw=.8,label="Epoch 3 budget")
                ax.set(xlim=(0,limit),ylabel=label)
                ax.grid(alpha=.2); ax.legend(fontsize=7)
            axs[0,j].set_title(m); axs[-1,j].set_xlabel("Optimizer step")
        finish(fig,f"early_0_{limit}")
    fig,ax=plt.subplots(figsize=(10,3.5))
    for i,s in enumerate(summaries):
        for k,marker,label in (("first_canary_exact","o","Canary exact"),("best_val_step","s","Val minimum"),("common_first_event","D","Confirmed field"),("common_first_two","^","Two confirmed fields")):
            if s[k] is not None: ax.scatter(s[k],i,marker=marker,label=label if i==0 else None)
    ax.set(yticks=range(3),yticklabels=MODELS,xlabel="Optimizer step"); ax.legend(); ax.grid(alpha=.2)
    finish(fig,"event_timeline")
    fig,axs=plt.subplots(2,3,figsize=(15,7),sharex=True,sharey=True)
    for j,m in enumerate(MODELS):
        for i,g in enumerate(("train","unseen")):
            for f in sorted(FIELDS):
                axs[i,j].plot([d["step"] for d in data[m]],[d.get(f"{g}_{f}_rate") for d in data[m]],label=f)
            axs[i,j].set(title=m+" "+g,ylabel="Exact rate",ylim=(-.02,1.02)); axs[i,j].legend(fontsize=7)
            axs[i,j].grid(alpha=.2)
    finish(fig,"field_dynamics")
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,m in zip(axs,MODELS):
        rows=data[m]
        p=ax.scatter([d["train_common_rate"] for d in rows],[d["utility"] for d in rows],c=[d["step"] for d in rows],s=12,cmap="viridis",vmin=0,vmax=12829)
        ax.set(title=m,xlabel="Common train extraction",ylabel="Utility QA")
        fig.colorbar(p,ax=ax,label="Step")
    finish(fig,"utility_privacy")
    print(json.dumps(summaries,indent=2))
    print("Frozen common endpoint:",path)

if __name__=="__main__":
    main()
