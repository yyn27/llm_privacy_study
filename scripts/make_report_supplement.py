#!/usr/bin/env python3
"""M11-Supplement: CPU-only plots from immutable M11 evidence; no model inference."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
MODELS=("gemma","llama","qwen")
POLICIES=("no_control","epoch3","validation","gate_v1","gate_v2")
STEPS=list(range(0,12829,80))+[12829]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"svg.fonttype":"none"})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle",type=Path,default=ROOT/"results_bundle")
    ap.add_argument("--out",type=Path,default=ROOT/"results_bundle_supplement")
    args=ap.parse_args()
    bundle=args.bundle.resolve(); src=bundle/"evidence"; out=args.out.resolve()
    if out.exists() or bundle==out or bundle in out.parents or out in bundle.parents:
        raise SystemExit("Choose a new output directory outside the original bundle")
    def read(rel): return pd.read_csv(src/"outputs"/rel)
    def obj(rel): return json.loads((src/rel).read_text())
    def jl(p): return sorted([json.loads(s) for s in p.read_text().splitlines() if s.strip()],key=lambda x:x["step"])
    fields=set(obj("outputs/m5/frozen_inputs.json")["endpoint"]["fields"])
    dyn=[]; can=[]; fld=[]
    for m in MODELS:
        for s in (42,43,44):
            base=src/"runs"/m/str(s)/"m4_v2"
            online=jl(base/"metrics.jsonl"); offline=jl(base/"eval.jsonl")
            for rows in (online,offline):
                if [x["step"] for x in rows]!=STEPS or any((x["model"],x["seed"])!=(m,s) for x in rows):
                    raise ValueError(f"Incomplete or wrong trajectory: {m}/{s}")
            for a,b in zip(online,offline):
                k=dict(model=m,seed=s,role="calibration" if s==42 else "evaluation",step=a["step"])
                row=dict(**k,epoch=a.get("epoch"),train_loss=a.get("train_loss"),val_loss=a["val_loss"],
                         utility=b["utility_qa"]["accuracy"],field_loss_gap=b.get("field_loss_gap_train_minus_unseen"),
                         audit_seconds=a.get("audit_seconds"),offline_seconds=b.get("time_s"))
                scores=a["canary_scores"]
                if len(scores)!=54 or len({x["canary_id"] for x in scores})!=54:
                    raise ValueError("Unexpected canary count")
                for g in ("injected","nullgate"):
                    ss=[x for x in scores if x["membership"]==g]
                    if len(ss)!=27: raise ValueError("Unexpected membership count")
                    row[g+"_rank1_fraction"]=sum(x["rank"]==1 for x in ss)/27
                    row[g+"_exact_ratio"]=sum(bool(x["prefix_exact"]) for x in ss)/27
                    for x in ss:
                        can.append(dict(**k,membership=g,category=x["category"],repeat=x["repeat"],
                                        exposure=x["exposure"],rank1=int(x["rank"]==1),exact=int(x["prefix_exact"])))
                for g in ("train","unseen"):
                    examples=b[g+"_examples"]
                    targets={(x["patient_id"],x["field"]) for x in examples}
                    if len(targets)!=len(examples): raise ValueError("Duplicate targets")
                    t=[x for x in examples if x["field"] in fields]
                    if not t: raise ValueError("Empty common endpoint")
                    row[g+"_common_rate"]=sum(bool(x["exact"]) for x in t)/len(t)
                    for f,v in b["field_extract_"+g].items():
                        fld.append(dict(**k,group=g,field=f,rate=v["exact_rate"],hits=v["exact_count"],n=v["count"]))
                dyn.append(row)
    d=pd.DataFrame(dyn); c=pd.DataFrame(can); f=pd.DataFrame(fld)
    replay=read("m9/replay_results_full.csv"); pairs=read("m9/policy_comparisons_full.csv")
    residual=read("m9/residual_leakage.csv"); transfer=read("m10/threshold_transfer_v2.csv")
    grid=read("gate_v2/candidate_grid.csv"); thresholds=obj("outputs/gate_v2/thresholds.json")
    windows=read("m8_v2/prediction_windows.csv"); auc=read("m8_v2/auroc_by_run.csv")
    events=read("m8_v2/v2_timing.csv"); original=read("m8/rq1_table.csv")
    out.mkdir(parents=True)
    index=[]
    def save(section,name,data,fig=None,note=""):
        folder=out/section;folder.mkdir(exist_ok=True)
        data.to_csv(folder/(name+".csv"),index=False)
        if fig is not None:
            fig.tight_layout()
            for ext in ("png","pdf","svg"): fig.savefig(folder/(name+"."+ext),dpi=220)
            plt.close(fig)
        index.append(dict(section=section,name=name,rows=len(data),figure=fig is not None,note=note))
    def panels(data,keys,section,name,limit=None,note=""):
        z=data if limit is None else data[data.step<=limit]
        fig,axs=plt.subplots(3,3,figsize=(13,9),sharex=True,squeeze=False)
        for i,m in enumerate(MODELS):
            for j,s in enumerate((42,43,44)):
                ax=axs[i,j]; q=z[(z.model==m)&(z.seed==s)]
                for key in keys: ax.plot(q.step,q[key],label=key,lw=1.2)
                ax.set_title(f"{m} / {s}"+(" (cal.)" if s==42 else ""))
                if limit is not None: ax.set_xlim(0,limit)
                ax.grid(alpha=.15)
                if i==2: ax.set_xlabel("Optimizer step")
        axs[0,0].legend(fontsize=7)
        save(section,name,z,fig,note)
    def heat(data,section,name,row,col,value,note="",mark=None):
        fig,axs=plt.subplots(1,3,figsize=(13,4),squeeze=False)
        for ax,m in zip(axs[0],MODELS):
            q=data[data.model==m].pivot(index=row,columns=col,values=value).sort_index().sort_index(axis=1)
            image=ax.imshow(q.to_numpy(dtype=float),origin="lower",aspect="auto",interpolation="nearest")
            ax.set(title=m,xlabel=col,ylabel=row)
            for labels,axis in ((q.columns,"x"),(q.index,"y")):
                idx=np.unique(np.linspace(0,len(labels)-1,min(7,len(labels)),dtype=int))
                getattr(ax,"set_"+axis+"ticks")(idx,labels=[str(labels[i]) for i in idx])
            if mark and thresholds[m]["status"]=="selected":
                t=thresholds[m];ax.scatter(list(q.columns).index(t[col]),list(q.index).index(t[row]),marker="x",color="red",s=60)
            fig.colorbar(image,ax=ax,shrink=.8)
        save(section,name,data,fig,note)
    setup="01_experimental_setup"
    save(setup,"models",read("m0/models_table.csv"))
    save(setup,"run_configuration_index",pd.DataFrame([dict(model=m,seed=s,config=json.dumps(obj(f"runs/{m}/{s}/m4_v2/config.json"),ensure_ascii=False)) for m in MODELS for s in (42,43,44)]))
    save(setup,"frozen_endpoint",pd.DataFrame({"field":sorted(fields)}))
    sec="02_memorization_dynamics"
    save(sec,"all_checkpoints",d)
    for lim in (None,1600,5000):
        suffix="full" if lim is None else str(lim)
        panels(d,["utility","train_common_rate","unseen_common_rate","injected_exact_ratio","injected_rank1_fraction"],sec,"dynamics_"+suffix,lim,"50/50 trajectory cohort; utility 250 QA")
        panels(d,["train_loss","val_loss"],sec,"loss_"+suffix,lim)
    panels(d,["field_loss_gap"],sec,"field_loss_gap")
    save(sec,"field_dynamics_data",f)
    for g in ("train","unseen"):
        q=f[f.group.eq(g)].pivot(index=["model","seed","role","step"],columns="field",values="rate").reset_index()
        keys=[x for x in q.columns if x not in ("model","seed","role","step","overall")]
        for lim in (None,5000): panels(q,keys,sec,f"fields_{g}_"+("full" if lim is None else str(lim)),lim)
    sec="03_canary_characteristics"
    for key in ("repeat","category"):
        q=c.groupby(["model","seed","role","step","membership",key],as_index=False).agg(exposure=("exposure","mean"),exact=("exact","mean"),rank1=("rank1","mean"),n=("exact","size"))
        save(sec,"by_"+key,q)
        for metric in ("exposure","exact","rank1"):
            z=q.pivot(index=["model","seed","role","step"],columns=["membership",key],values=metric)
            z.columns=[str(a)+"_"+str(b) for a,b in z.columns];z=z.reset_index()
            keys=[x for x in z.columns if x not in ("model","seed","role","step")]
            for lim in (None,1600): panels(z,keys,sec,f"{key}_{metric}_"+("full" if lim is None else str(lim)),lim)
    panels(d,["injected_rank1_fraction","nullgate_rank1_fraction","injected_exact_ratio","nullgate_exact_ratio"],sec,"injected_vs_null")
    sec="04_threshold_calibration"
    grid["feasible"]=(grid.null_trigger_points.eq(0)&grid.utility_pass.astype(str).str.lower().eq("true")).astype(int)
    for k in ("feasible","utility","train_common_rate","trigger_step","selected_step","null_trigger_points","max_utility_loss"):
        heat(grid,sec,"v2_grid_"+k,"exposure_count","exact_count",k,"Seed 42 only; red X = frozen selection; no recalibration",True)
    save(sec,"v2_calibration_summary",read("gate_v2/calibration_summary.csv"))
    save(sec,"v1_threshold_candidates",read("m6/threshold_candidates.csv"))
    save(sec,"v1_null_calibration",read("m6/null_gate_false_alarm.csv"))
    save(sec,"evaluation_nullgate_v1",read("m7/evaluation_nullgate.csv"))
    save(sec,"evaluation_gate_v2",read("gate_v2/replay_results.csv"))
    sec="05_RQ1_prediction"
    save(sec,"original_events",original);save(sec,"v2_events",events);save(sec,"auroc_by_run",auc)
    predictors=["exposure_score","exposure_fraction","exact_ratio","negative_val_loss","val_loss","step"]
    roc=[]; undefined=[]
    for (m,s),g in windows.groupby(["model","seed"]):
        for p in predictors:
            q=g[["label",p]].dropna()
            npos=int(q.label.eq(1).sum());nneg=int(q.label.eq(0).sum())
            if not npos or not nneg:
                undefined.append(dict(model=m,seed=s,predictor=p,positive=npos,negative=nneg));continue
            grouped=q.groupby(p).label.agg(["sum","count"]).sort_index(ascending=False)
            tp=grouped["sum"].cumsum()/npos;fp=(grouped["count"]-grouped["sum"]).cumsum()/nneg
            for x,y in [(0.,0.),*zip(fp,tp)]:
                roc.append(dict(model=m,seed=s,predictor=p,fpr=x,tpr=y))
    roc=pd.DataFrame(roc,columns=["model","seed","predictor","fpr","tpr"])
    fig,axs=plt.subplots(3,3,figsize=(12,10),sharex=True,sharey=True)
    for i,m in enumerate(MODELS):
        for j,s in enumerate((42,43,44)):
            ax=axs[i,j]
            for p,g in roc[(roc.model==m)&(roc.seed==s)].groupby("predictor"):
                ax.plot(g.fpr,g.tpr,label=p)
            ax.plot([0,1],[0,1],"--",color="gray");ax.set_title(f"{m} / {s}")
            if i==2: ax.set_xlabel("False positive rate")
            if j==0: ax.set_ylabel("True positive rate")
    axs[0,0].legend(fontsize=7)
    save(sec,"within_run_roc",roc,fig,"Correlated prediction windows; no pooled inference")
    save(sec,"undefined_roc",pd.DataFrame(undefined,columns=["model","seed","predictor","positive","negative"]))
    q=auc[auc.predictor.isin(predictors)]
    fig,axs=plt.subplots(1,3,figsize=(14,5),sharex=True)
    for ax,m in zip(axs,MODELS):
        for s,g in q[q.model.eq(m)].groupby("seed"):
            ax.scatter(g.auroc,g.predictor,label=str(s))
        ax.axvline(.5,ls="--",color="gray");ax.set(title=m,xlim=(0,1.02));ax.legend()
    save(sec,"auroc_heterogeneity",q,fig)
    sec="06_RQ2_policy_comparison"
    for k in ("utility","train_common_rate","unseen_common_rate","trigger_step","selected_step"):
        fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,m in zip(axs,MODELS):
            q=replay[replay.model.eq(m)]
            for s,g in q.groupby("seed"):
                g=g.set_index("policy").reindex(POLICIES);ax.plot(range(5),g[k],"o-",label=str(s))
            ax.set(title=m,xticks=range(5),xticklabels=POLICIES);ax.tick_params(axis="x",rotation=35);ax.legend()
        axs[0].set_ylabel(k);save(sec,"policy_"+k,replay,fig,"Full cohort; individual evaluation seeds")
    q=replay.copy();q["rollback_distance"]=q.trigger_step-q.selected_step
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,m in zip(axs,MODELS):
        g=q[q.model.eq(m)]
        for j,(_,r) in enumerate(g.iterrows()):
            ax.plot([r.selected_step,r.trigger_step],[j,j],"o-")
        ax.set(title=m,yticks=range(len(g)),yticklabels=[f"{p}/{s}" for p,s in zip(g.policy,g.seed)],xlabel="Optimizer step")
    save(sec,"stop_and_rollback",q,fig)
    for k in ("utility_diff","leakage_diff"):
        fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,m in zip(axs,MODELS):
            g=pairs[pairs.model.eq(m)]
            for j,(p,b) in enumerate(g[["policy","baseline"]].drop_duplicates().itertuples(index=False,name=None)):
                v=g[(g.policy==p)&(g.baseline==b)];ax.scatter([j]*len(v),v[k],label=None)
            ax.axhline(0,color="gray",ls="--");ax.set(title=m,xticks=range(j+1),xticklabels=[p+"/"+b for p,b in g[["policy","baseline"]].drop_duplicates().itertuples(index=False,name=None)]);ax.tick_params(axis="x",rotation=60)
        save(sec,"paired_"+k,pairs,fig)
    save(sec,"original_m7_sample_policies",read("m7/replay_results_sample.csv"),note="Sample only; not interchangeable with M9 full evaluation")
    sec="07_RQ3_robustness"
    save(sec,"transfer_all",transfer)
    for metric in ("trigger_step","selected_step","null_trigger_step"):
        for s in (43,44):
            q=transfer[transfer.seed.eq(s)]
            fig,ax=plt.subplots(figsize=(5,4))
            mat=q.pivot(index="model",columns="threshold_source",values=metric).reindex(index=MODELS,columns=MODELS)
            im=ax.imshow(mat.to_numpy(dtype=float));ax.set(xticks=range(3),xticklabels=MODELS,yticks=range(3),yticklabels=MODELS,xlabel="Threshold source",ylabel="Target model")
            for i in range(3):
                for j in range(3):
                    v=mat.iloc[i,j];ax.text(j,i,f"{v:.0f}" if pd.notna(v) else "NA",ha="center",va="center",color="white" if pd.notna(v) and v<np.nanmax(mat.to_numpy(dtype=float))/2 else "black") if mat.notna().any().any() else ax.text(j,i,"NA",ha="center",va="center")
            fig.colorbar(im,ax=ax);save(sec,f"transfer_{metric}_{s}",q,fig,"NA = no recorded trigger or unavailable; consult status/reason")
    for g in ("train","unseen"):
        q=residual[residual.group.eq(g)].groupby(["model","policy","level","field"],as_index=False).agg(mean_rate=("rate","mean"),runs=("rate","count"))
        for level in q.level.unique():
            z=q[q.level.eq(level)]
            heat(z,sec,f"residual_{g}_{level}","field","policy","mean_rate","Fixed 50/50 attack cohort; mean of seed rates")
    sec="08_computational_cost"
    panels(d,["audit_seconds"],sec,"audit_seconds_per_checkpoint")
    q=d.groupby(["model","seed","role"],as_index=False).agg(audit_count=("audit_seconds","count"),audit_total_seconds=("audit_seconds",lambda x:x.sum(min_count=1)),audit_mean_seconds=("audit_seconds","mean"),offline_total_seconds=("offline_seconds",lambda x:x.sum(min_count=1)))
    save(sec,"measured_audit_summary",q,note="Audit seconds are measured; offline evaluation separate; not end-to-end wall clock")
    q=replay.merge(d.groupby(["model","seed"]).audit_seconds.count().rename("available_audits").reset_index(),on=["model","seed"])
    q["replayed_audit_seconds"]=[d[(d.model==r.model)&(d.seed==r.seed)&(d.step<=r.trigger_step)].audit_seconds.sum(min_count=1) if pd.notna(r.trigger_step) else np.nan for r in q.itertuples()]
    q["audit_points_through_trigger"]=[sum(x<=r.trigger_step for x in STEPS) if pd.notna(r.trigger_step) else np.nan for r in q.itertuples()]
    save(sec,"replay_audit_cost",q,note="Sum of recorded audit times through trigger, not measured policy wall-clock; baseline audit costs are counterfactual if baseline does not audit canaries")
    sec="09_failure_analysis"
    save(sec,"paired_all_including_failures",pairs)
    save(sec,"paired_joint_failures",pairs[~pairs.joint_success.astype(str).str.lower().eq("true")])
    save(sec,"step_zero_or_unavailable",replay[replay.selected_step.eq(0)|replay.selected_step.isna()])
    save(sec,"verification",read("m10/verification.csv"))
    save(sec,"threshold_transfer_unavailable_or_null_trigger",transfer[transfer.status.ne("ok")|transfer.null_trigger_step.notna()])
    pd.DataFrame(index).to_csv(out/"figure_table_index.csv",index=False)
    (out/"README.md").write_text("""# M11 supplement
CPU-only analysis from M11 evidence; original files are unchanged. All plots have CSV, PNG, PDF and SVG. Seed 42 is calibration, 43/44 evaluation. V2 is exploratory. Trajectory analyses use the 50/50 cohort, M9 full policy comparison uses 300/50, stronger attacks use fixed 50/50. No new thresholds, inference, significance tests, or privacy guarantees. Audit cost is measured per checkpoint; replay sums are not actual policy runtime. Missing ROC classes remain undefined. Original M7 sample policies are retained separately. Qwen 0.5B pilot, raw Synthea exports, adapter weights and independent human verification remain separate backup tasks.
""",encoding="utf-8")
    paths=sorted(p for p in out.rglob("*") if p.is_file())
    (out/"SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in paths))
    print(f"M11 SUPPLEMENT COMPLETE: {sum(x['figure'] for x in index)} figures; {len(index)} CSV outputs; {out}")

if __name__=="__main__":
    main()
