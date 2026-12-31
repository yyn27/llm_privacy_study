#!/usr/bin/env python3
"""CPU-only paper figures/tables for the exploratory reference sensitivity experiment.
Recompute baseline costs from original logs; never modify experimental inputs.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"outputs/reference_sensitivity"
OUT = SRC/"paper_results"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["qwen","llama","gemma"]
BUDGETS = [100,250,500,1000]
RUNS = [(m,s) for m in MODELS for s in (43,44)]
KEY = ["model","seed"]
POLICIES = ["epoch3","validation","gate_v2_1000","gate_v2_500"]
LABELS = ["Epoch 3","Validation","Gate V2 (1000)","Gate V2 (500)"]
BLUE = "#486680"
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":10,
    "axes.labelsize":10,"axes.titlesize":11,"axes.linewidth":.8,
    "axes.spines.top":False,"axes.spines.right":False,
    "pdf.fonttype":42,"ps.fonttype":42,"savefig.facecolor":"white"})

def save(fig,name):
    for ext in ("png","pdf","svg"):
        fig.savefig(OUT/f"{name}.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)

def csv(df,name):
    df.to_csv(OUT/f"{name}.csv",index=False)

def grid(ax,axis="y"):
    ax.grid(axis=axis,ls="--",lw=.5,color="#dddddd")
    ax.set_axisbelow(True)

def require(ok,message):
    if not ok:
        raise ValueError(message)

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def mean_ratio(a,b):
    return 100*(1-a/b)

def main():
    p=pd.read_csv(SRC/"policy_summary.csv")
    c=pd.read_csv(SRC/"checkpoint_summary.csv")
    expected={(m,s,n) for m,s in RUNS for n in BUDGETS}
    require(len(p)==24 and set(p[KEY+["reference_count"]].itertuples(index=False,name=None))==expected,
            "Expected all 24 policy rows")
    require(len(c)==264 and set(c[KEY+["reference_count","step"]].itertuples(index=False,name=None))
            =={(*k,t) for k in expected for t in range(0,801,80)}, "Expected all 264 audit rows")
    require(p.complete_window.astype(str).str.lower().eq("true").all() and p.observed_through.eq(800).all(),
            "Incomplete early window")
    require(p.trigger_step.notna().all() and p.selected_step.notna().all(), "Missing stop/selected step")
    require((c.audit_seconds>0).all() and np.isfinite(c.audit_seconds).all(), "Invalid timings")
    require((p.replay_total_seconds>0).all(), "Invalid replay costs")
    keys=KEY+["reference_count"]
    a=c.groupby(keys,as_index=False).agg(mean_audit_s=("audit_seconds","mean"))
    d=p.merge(a,on=keys,validate="one_to_one")
    orig=d[d.reference_count==1000][KEY+["mean_audit_s","replay_total_seconds",
        "trigger_step","selected_step"]].rename(columns={"mean_audit_s":"original_mean_audit_s",
        "replay_total_seconds":"original_total_s","trigger_step":"original_trigger",
        "selected_step":"original_selected"})
    d=d.merge(orig,on=KEY,validate="many_to_one")
    d["decision_match"]=(d.trigger_step==d.original_trigger)&(d.selected_step==d.original_selected)
    d["null_trigger"]=d.null_trigger_step.notna()
    d["audit_reduction_pct"]=mean_ratio(d.mean_audit_s,d.original_mean_audit_s)
    d["total_minutes"]=d.replay_total_seconds/60
    d["audit_minutes"]=d.observed_audit_seconds/60
    d["other_minutes"]=d.total_minutes-d.audit_minutes
    d["utility_pct"]=d.utility*100
    csv(d,"table_reference_by_run")
    summary=d.groupby("reference_count",as_index=False).agg(
        runs=("seed","size"),mean_audit_s=("mean_audit_s","mean"),
        mean_trigger_step=("trigger_step","mean"),mean_selected_step=("selected_step","mean"),
        decision_matches=("decision_match","sum"),null_triggers=("null_trigger","sum"),
        mean_utility_pct=("utility_pct","mean"),mean_train_common_rate_sample=("train_common_rate_sample","mean"),
        mean_unseen_common_rate_sample=("unseen_common_rate_sample","mean"),
        mean_total_minutes=("total_minutes","mean"),mean_audit_minutes=("audit_minutes","mean"))
    base=summary.set_index("reference_count").loc[1000]
    summary["audit_reduction_pct"]=mean_ratio(summary.mean_audit_s,base.mean_audit_s)
    summary["total_reduction_pct"]=mean_ratio(summary.mean_total_minutes,base.mean_total_minutes)
    csv(summary,"table_reference_summary")
    model=d.groupby(["model","reference_count"],as_index=False).agg(
        mean_audit_s=("mean_audit_s","mean"),mean_total_minutes=("total_minutes","mean"),
        mean_utility_pct=("utility_pct","mean"),decision_matches=("decision_match","sum"),
        null_triggers=("null_trigger","sum"))
    old=model[model.reference_count==1000][["model","mean_audit_s","mean_total_minutes"]].rename(
        columns={"mean_audit_s":"original_audit_s","mean_total_minutes":"original_total_minutes"})
    model=model.merge(old,on="model",validate="many_to_one")
    model["audit_reduction_pct"]=mean_ratio(model.mean_audit_s,model.original_audit_s)
    model["total_reduction_pct"]=mean_ratio(model.mean_total_minutes,model.original_total_minutes)
    csv(model,"table_reference_by_model")

    # Figure 1: two separate axes, no dual axis and no overlapping run labels.
    fig,axs=plt.subplots(1,2,figsize=(7.6,3.3),layout="constrained")
    x=np.arange(len(BUDGETS))
    for ax in axs:
        ax.set_xticks(x,[str(n) for n in BUDGETS])
        ax.set_xlabel("Reference candidates per category")
        grid(ax)
    for m,marker,color in zip(MODELS,["o","s","^"],["#486680","#777777","#b16b38"]):
        z=model[model.model==m].set_index("reference_count").loc[BUDGETS]
        axs[0].plot(x,z.mean_audit_s,marker=marker,color=color,lw=1.4,label=m.capitalize())
        # Qwen collapses at small budgets; Llama/Gemma nearly overlap, so
        # utility panel instead presents aggregate mean with exact matches below.
    axs[0].set(ylabel="Mean audit time (s)",title="(a) Audit cost",ylim=(0,None))
    axs[0].legend(frameon=False,loc="upper left")
    z=summary.set_index("reference_count").loc[BUDGETS]
    axs[1].bar(x,z.mean_utility_pct,color=[BLUE if n==500 else "#b9c9d5" for n in BUDGETS],width=.58)
    for i,r in enumerate(z.itertuples()):
        axs[1].text(i,r.mean_utility_pct+2,f"{r.mean_utility_pct:.1f}",ha="center",fontsize=9)
        axs[1].text(i,5,f"{int(r.decision_matches)}/6",ha="center",fontsize=9,color="#222222")
    axs[1].set(ylabel="Mean utility accuracy (%)",title="(b) Utility and decision agreement",ylim=(0,112))
    save(fig,"fig_reference_sensitivity")
    csv(model,"fig_reference_sensitivity_audit")
    csv(summary,"fig_reference_sensitivity_utility")

    # Recompute all timing comparisons from the original trajectory; do not
    # subtract the Canary cost from an already adjusted value.
    m9_path=ROOT/"outputs/m9/replay_results_full.csv"
    m9=pd.read_csv(m9_path)
    costs=[]
    for m,s in RUNS:
        path=ROOT/"runs"/m/str(s)/"m4_v2/metrics.jsonl"
        rows=read_jsonl(path)
        steps=[r["step"] for r in rows]
        require(steps==list(range(0,12829,80))+[12829],f"Incomplete trajectory {m} {s}")
        elapsed=np.array([r["time_s"]["train_elapsed"] for r in rows],dtype=float)
        audit=np.array([r["audit_seconds"] for r in rows],dtype=float)
        require(np.isfinite(elapsed).all() and np.isfinite(audit).all()
                and (np.diff(elapsed)>=0).all() and (audit>=0).all(),f"Invalid timer {m} {s}")
        other=elapsed-np.cumsum(audit)
        require((other>=-1e-6).all(),f"Negative non-audit time {m} {s}")
        lookup=dict(zip(steps,other))
        for pol in ("no_control","epoch3","validation","gate_v1","gate_v2"):
            rr=m9[(m9.model==m)&(m9.seed==s)&(m9.policy==pol)]
            require(len(rr)==1,f"Missing/duplicate M9 policy {m} {s} {pol}")
            r=rr.iloc[0]
            trigger=int(r.trigger_step); selected=int(r.selected_step)
            require(trigger in lookup,f"Missing trigger {trigger}")
            if pol.startswith("gate"):
                t=float(elapsed[steps.index(trigger)])
                au=float(np.cumsum(audit)[steps.index(trigger)])
                tag="gate_v2_1000" if pol=="gate_v2" else pol
            else:
                t=float(lookup[trigger]); au=0.; tag=pol
            costs.append(dict(model=m,seed=s,policy=tag,trigger_step=trigger,
                selected_step=selected,utility=r.utility,train_common_rate_full=r.train_common_rate,
                audit_minutes=au/60,other_minutes=float(lookup[trigger])/60,total_minutes=t/60))
            if pol=="gate_v2":
                q=d[(d.model==m)&(d.seed==s)&(d.reference_count==500)].iloc[0]
                require(int(q.trigger_step)==trigger and int(q.selected_step)==selected,
                    "500 budget does not match original M9 checkpoint")
                require(np.isclose(q.other_minutes*60,lookup[trigger],atol=1e-5),
                    "Mismatch between policy summary and original non-audit timing")
                costs.append(dict(model=m,seed=s,policy="gate_v2_500",trigger_step=trigger,
                    selected_step=selected,utility=r.utility,train_common_rate_full=r.train_common_rate,
                    audit_minutes=q.audit_minutes,other_minutes=q.other_minutes,total_minutes=q.total_minutes))
    costs=pd.DataFrame(costs)
    csv(costs,"table_policy_cost_by_run")
    means=costs.groupby("policy",as_index=False).agg(
        runs=("seed","size"),mean_trigger_step=("trigger_step","mean"),
        mean_selected_step=("selected_step","mean"),mean_utility=("utility","mean"),
        mean_train_common_rate_full=("train_common_rate_full","mean"),
        mean_audit_minutes=("audit_minutes","mean"),mean_other_minutes=("other_minutes","mean"),
        mean_total_minutes=("total_minutes","mean"))
    csv(means,"table_policy_cost_summary")
    q=costs.pivot(index=KEY,columns="policy",values="total_minutes").reset_index()
    for pol in ("epoch3","validation","gate_v2_1000"):
        q[f"reduction_vs_{pol}_pct"]=mean_ratio(q.gate_v2_500,q[pol])
    csv(q,"table_paired_cost_comparison")

    # Figure 2: four comparable early stopping strategies. No-control and V1
    # remain in tables; no-control compresses the axis and V1 destroys utility.
    z=means.set_index("policy").loc[POLICIES]
    fig,ax=plt.subplots(figsize=(6.8,3.6),layout="constrained")
    x=np.arange(len(POLICIES))
    ax.bar(x,z.mean_other_minutes,width=.58,color="#b9c9d5",edgecolor="#333333",lw=.5,label="Other recorded time")
    ax.bar(x,z.mean_audit_minutes,bottom=z.mean_other_minutes,width=.58,color=BLUE,
           edgecolor="#333333",lw=.5,hatch="//",label="Canary audit")
    for i,pol in enumerate(POLICIES):
        r=z.loc[pol]
        ax.text(i,r.mean_total_minutes+.6,f"{r.mean_total_minutes:.2f}",ha="center",fontsize=9)
    ax.set_xticks(x,LABELS,rotation=12,ha="right")
    ax.set(ylabel="Estimated time to trigger (min)",ylim=(0,max(z.mean_total_minutes)*1.23))
    grid(ax)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.16),ncol=2,frameon=False)
    save(fig,"fig_policy_cost_comparison")
    csv(z.reset_index(),"fig_policy_cost_comparison")
    inputs=[SRC/"policy_summary.csv",SRC/"checkpoint_summary.csv",m9_path]+[
        ROOT/"runs"/m/str(s)/"m4_v2/metrics.jsonl" for m,s in RUNS]
    (OUT/"input_sha256.json").write_text(json.dumps({str(f.relative_to(ROOT)):
        hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},indent=2)+"\n")
    (OUT/"README.md").write_text("""# Reference sensitivity: paper results

- Seeds 43/44, three models; first 0–800 steps. All means are descriptive.
- Figure 1(a): mean of measured audit times at 11 checkpoints per run.
- Figure 1(b): utility at selected checkpoint; labels inside bars are the number
  of identical trigger/selected decisions relative to 1000 references (out of six).
- Figure 2: replay cost through trigger, not selected checkpoint.
  Baselines subtract Canary audits; remaining time includes validation,
  checkpoint saving and other operations. Gate costs replace the original audit
  sum with measured reduced-budget audit times. No independent end-to-end timing,
  initialization, calibration or rollback overhead included.
- 500-reference M9 full-cohort metrics are reused only after exact matching of
  both trigger and selected checkpoint. This is not a new full-cohort evaluation.
- 100/250/500 comparison is exploratory, not independently calibrated; null
  triggers refer only to the early window. No significance tests or guarantees.
- Relative reductions in summary tables are ratios of means; paired table
  includes individual run reductions. Source CSVs and hashes are retained.
""")
    print(summary.to_string(index=False))
    print(means.to_string(index=False))
    print("PAPER RESULTS COMPLETE:",OUT)

if __name__=="__main__":
    main()
