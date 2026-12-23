#!/usr/bin/env python3
"""M11: offline evidence bundle. Never trains, recalibrates or loads adapters."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("gemma", "llama", "qwen")
POLICIES = ("no_control", "epoch3", "validation", "gate_v1", "gate_v2")
KEY = ["model", "seed", "policy"]
EXPECTED = {(m,s,p) for m in MODELS for s in (43,44) for p in POLICIES}
REQUIRED = [
    "outputs/m5/frozen_inputs.json", "outputs/m5/run_index.csv",
    "outputs/m6/thresholds.json", "outputs/gate_v2/thresholds.json",
    "outputs/gate_v2/protocol.json", "outputs/gate_v2/dynamics.csv",
    "outputs/m8/rq1_table.csv", "outputs/m8_v2/auroc_summary.csv",
    "outputs/m8_v2/auroc_by_run.csv", "outputs/m8_v2/v2_timing.csv",
    "outputs/m9/replay_results_full.csv", "outputs/m9/policy_comparisons_full.csv",
    "outputs/m9/residual_leakage.csv", "outputs/m9/attack_protocol.json",
    "outputs/m10/verification.csv", "outputs/m10/threshold_transfer_v2.csv",
]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def csv(rel):
    return pd.read_csv(ROOT/rel)

def check_keys(d, name):
    if d.duplicated(KEY).any() or set(d[KEY].itertuples(index=False,name=None)) != EXPECTED:
        raise ValueError(name+": expected 30 unique evaluation decisions")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot-dir",type=Path,help="Directory of original Qwen 0.5B pilot evidence")
    ap.add_argument("--out",type=Path,default=ROOT/"results_bundle")
    args=ap.parse_args()
    dest=args.out.resolve()
    if dest == ROOT or any(dest == ROOT/x or (ROOT/x) in dest.parents for x in ("outputs","configs","docs","scripts","runs","data","canaries_v2")):
        raise SystemExit("Output must be outside input directories")
    if dest.exists():
        raise SystemExit(f"{dest} already exists; use --out with a new directory to preserve evidence")
    missing=[p for p in REQUIRED if not (ROOT/p).is_file()]
    for m in MODELS:
        for s in (42,43,44):
            for name in ("config.json","metrics.jsonl","eval.jsonl"):
                p=f"runs/{m}/{s}/m4_v2/{name}"
                if not (ROOT/p).is_file(): missing.append(p)
        for s in (43,44):
            p=f"outputs/m9/audit_preview/{m}/{s}/audit_log.json"
            if not (ROOT/p).is_file(): missing.append(p)
    if missing: raise SystemExit("Missing required evidence:\n"+"\n".join(missing))
    if args.pilot_dir and (not args.pilot_dir.is_dir() or args.pilot_dir.resolve() in dest.parents or dest == args.pilot_dir.resolve()): raise SystemExit("Invalid pilot directory or output nested within pilot")
    frozen=json.loads((ROOT/REQUIRED[0]).read_text())
    protocol=json.loads((ROOT/"outputs/gate_v2/protocol.json").read_text())
    for rel,h in {**frozen["inputs"],**protocol["calibration_inputs"]}.items():
        if sha(ROOT/rel)!=h: raise ValueError("Frozen input changed: "+rel)
    r=csv("outputs/m9/replay_results_full.csv")
    v=csv("outputs/m10/verification.csv")
    check_keys(r,"M9"); check_keys(v,"M10")
    if not v.passed.astype(str).str.lower().eq("true").all():
        raise ValueError("M10 verification not all PASS")
    j=r.merge(v,on=KEY,suffixes=("_m9","_m10"),validate="one_to_one")
    for k in ("selected_step","trigger_step","reason"):
        a,b=j[k+"_m9"],j[k+"_m10"]
        if not (a.eq(b)|(a.isna()&b.isna())).all(): raise ValueError("M9/M10 mismatch: "+k)
    residual=csv("outputs/m9/residual_leakage.csv")
    if residual.duplicated(KEY+["group","level","field"]).any(): raise ValueError("Duplicate residual rows")
    overall=residual[residual.field.eq("overall")]
    expected={(m,s,p,g,l) for m,s,p in EXPECTED for g in ("train","unseen") for l in ("L1","L2","L3","L1_L2_L3_union")}
    if set(overall[KEY+["group","level"]].itertuples(index=False,name=None))!=expected:
        raise ValueError("Incomplete attack coverage")
    if not ((residual.n>0)&(residual.hits>=0)&(residual.hits<=residual.n)&((residual.rate-residual.hits/residual.n).abs()<1e-9)).all():
        raise ValueError("Invalid attack rates")
    transfer=csv("outputs/m10/threshold_transfer_v2.csv")
    if transfer.duplicated(["model","seed","threshold_source"]).any() or set(transfer[["model","seed","threshold_source"]].itertuples(index=False,name=None))!={(m,s,t) for m in MODELS for s in (43,44) for t in MODELS}:
        raise ValueError("Incomplete threshold transfer")
    pairs=csv("outputs/m9/policy_comparisons_full.csv")
    if pairs.duplicated(KEY+["baseline"]).any() or set(pairs[KEY+["baseline"]].itertuples(index=False,name=None))!={(m,s,p,b) for m in MODELS for s in (43,44) for p in ("gate_v1","gate_v2") for b in POLICIES[:3]}:
        raise ValueError("Incomplete paired comparisons")
    dest.mkdir(parents=True)
    tables=dest/"tables"; figs=dest/"figures"
    tables.mkdir(); figs.mkdir()
    copied=set()
    def copy(p):
        rel=p.relative_to(ROOT)
        target=dest/"evidence"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
        copied.add(str(rel))
    # Preserve all existing milestone reports, including failed/negative results.
    allowed={".csv",".json",".jsonl",".txt",".log",".md",".yaml",".yml",".png",".pdf",".py"}
    for folder in (ROOT/"outputs",ROOT/"configs",ROOT/"docs",ROOT/"scripts"):
        if folder.is_dir():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in allowed and "__pycache__" not in p.parts:
                    copy(p)
    for m in MODELS:
        for s in (42,43,44):
            for p in sorted((ROOT/"runs"/m/str(s)/"m4_v2").iterdir()):
                if p.is_file() and p.suffix.lower() in allowed: copy(p)
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix in (".md",".py",".txt",".yaml",".yml") or p.name==".gitignore"): copy(p)
    # Preserve manifests and model-specific canary inputs, not raw Synthea exports.
    for folder in (ROOT/"data",ROOT/"canaries_v2"):
        if folder.is_dir():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and not p.is_symlink() and p.suffix in (".json",".jsonl",".csv",".txt",".md") and not any(x in p.parts for x in ("synthea_raw","raw")):
                    copy(p)
    if args.pilot_dir:
        for p in sorted(args.pilot_dir.resolve().rglob("*")):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in allowed:
                target=dest/"pilot"/p.relative_to(args.pilot_dir.resolve())
                target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
    def table(d,name):
        d.to_csv(tables/(name+".csv"),index=False)
    def figure(fig,ax,d,name):
        d.to_csv(figs/(name+".csv"),index=False)
        fig.tight_layout()
        for ext in ("png","pdf"): fig.savefig(figs/(name+"."+ext),dpi=200)
        plt.close(fig)
    table(r,"rq2_full_by_run"); table(pairs,"rq2_paired_comparisons")
    table(v,"m10_verification"); table(transfer,"rq3_threshold_transfer")
    table(residual,"rq3_residual_by_field")
    a=csv("outputs/m8_v2/auroc_summary.csv")
    table(a,"rq1_auroc_all"); table(csv("outputs/m8_v2/auroc_by_run.csv"),"rq1_auroc_by_run")
    timing=csv("outputs/m8_v2/v2_timing.csv")
    table(timing,"rq1_timing_v2"); table(csv("outputs/m8/rq1_table.csv"),"rq1_original")
    d=a[(a.role=="evaluation")&(a.model=="all")].copy()
    fig,ax=plt.subplots(figsize=(8,5))
    ax.barh(d.predictor,d.macro_run_auroc,color="#486680")
    ax.axvline(.5,color="gray",ls="--");ax.set(xlim=(0,1),xlabel="Macro within-run AUROC (defined runs only)")
    ax.invert_yaxis();figure(fig,ax,d,"fig01_rq1_auroc")
    d=timing[timing.role.eq("evaluation")].copy()
    fig,ax=plt.subplots(figsize=(6,5))
    for m,g in d.groupby("model"):
        ax.scatter(g.trigger_step,g.first_confirmed_leakage,label=m)
    lo=0;hi=max(1, d.trigger_step.max(), d.first_confirmed_leakage.max())
    ax.plot([lo,hi],[lo,hi],"--",color="gray");ax.set(xlabel="Gate V2 trigger step",ylabel="First confirmed leakage step")
    ax.legend();figure(fig,ax,d,"fig02_rq1_timing")
    cols=["utility","train_common_rate","unseen_common_rate","trigger_step","selected_step"]
    summary=r.groupby("policy")[cols].mean().reindex(POLICIES).reset_index()
    summary["runs"]=r.groupby("policy").size().reindex(POLICIES).values
    table(summary,"rq2_policy_means_descriptive")
    fig,ax=plt.subplots(figsize=(7,5))
    for p,g in r.groupby("policy"):
        ax.scatter(g.train_common_rate*100,g.utility*100,label=p,alpha=.75)
    ax.set(xlabel="Full-cohort common-field extraction (%)",ylabel="Utility accuracy (%)")
    ax.legend();figure(fig,ax,r,"fig03_rq2_tradeoff")
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(summary.policy,summary.selected_step,color="#486680")
    ax.set(ylabel="Mean selected optimizer step");ax.tick_params(axis="x",rotation=20)
    figure(fig,ax,summary,"fig04_rq2_selected_steps")
    d=overall.groupby(["policy","group","level"],as_index=False).agg(mean_rate=("rate","mean"),runs=("rate","count"))
    table(d,"rq3_residual_means_descriptive")
    for group in ("train","unseen"):
        sub=d[d.group.eq(group)]
        fig,ax=plt.subplots(figsize=(8,4.5))
        sub.pivot(index="policy",columns="level",values="mean_rate").reindex(POLICIES).mul(100).plot.bar(ax=ax)
        ax.set(ylabel="Mean extraction rate (%)",xlabel="");ax.tick_params(axis="x",rotation=20)
        figure(fig,ax,sub,"fig05_rq3_residual_"+group)
    dyn=csv("outputs/gate_v2/dynamics.csv")
    for (m,s),d in dyn.groupby(["model","seed"]):
        d=d.sort_values("step").copy();d["exposure_fraction"]=d.exposure_count/27
        fig,ax=plt.subplots(figsize=(8,4))
        for k in ("exposure_fraction","exact_ratio","train_common_rate","utility"):
            ax.plot(d.step,d[k],label=k)
        row=r[(r.model==m)&(r.seed==s)&(r.policy=="gate_v2")].iloc[0]
        for k,style in (("trigger_step","--"),("selected_step",":")):
            if pd.notna(row[k]): ax.axvline(row[k],color="black",ls=style,label=k)
        ax.set(xlabel="Optimizer step",ylabel="Fraction",title=f"{m}, seed {s}");ax.legend(fontsize=8)
        d["gate_v2_trigger_step"]=row.trigger_step;d["gate_v2_selected_step"]=row.selected_step
        figure(fig,ax,d,f"fig06_dynamics_{m}_{s}")
    # Inventory only: weights can be very large and are not copied by default.
    adapters=[]
    for p in sorted((ROOT/"runs").glob("*/*/m4_v2/adapters/step_*/adapter/adapter_config.json")):
        folder=p.parent
        adapters.append(dict(path=str(folder.relative_to(ROOT)),files=";".join(sorted(x.name for x in folder.iterdir() if x.is_file())),bytes=sum(x.stat().st_size for x in folder.iterdir() if x.is_file())))
    table(pd.DataFrame(adapters,columns=["path","files","bytes"]),"adapter_inventory")
    git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    (dest/"README.md").write_text(f"""# M11 reproducibility bundle (private local archive)

Repository commit: {git}

- Calibration: seed 42; evaluation: 43 and 44 (six evaluation runs).
- M9 full-cohort results are the RQ2 primary data; M9 attacks use the fixed 50/50 cohort, not the 300/50 full cohort.
- V1 is the original rule; V2 is exploratory and was developed after observing earlier results. No independent new seeds confirm V2.
- AUROC is descriptive, uses correlated windows and excludes undefined run AUROCs from macro averages. No significance or formal privacy guarantee is claimed.
- Retain original M8, V1, all baselines, undefined values, failure logs and transfer failures. The validation-loss comparator must not be omitted.
- M10 automated decision check: 30/30 PASS; independent human replication is still outstanding.
- Qwen 0.5B 3/5 epoch pilot: {"user-supplied directory archived; provenance must be reviewed" if args.pilot_dir else "original files not supplied; outstanding, not fabricated"}.
- All new figures have CSV data alongside them; the evidence directory preserves upstream outputs with original names. Older upstream plots may require their stage-specific source CSVs.
- Adapters are inventoried, not copied. Preserve runs/*/*/m4_v2/adapters separately before server expiry. Step 0 uses the base model. Raw Synthea exports and base-model weights are not included. Review bundle for credentials and machine paths before sharing; never push this archive to the public repository.

## Reproduction order

Use the repository commit above, the recorded environment/configs, model revisions and original frozen inputs. Follow evidence/docs/M1_execution.md, M2_execution.md, M2_v2_1000ref_benchmark.md, M3_execution.md and M3_next_steps.md for environment, data, canaries and smoke tests. The archived data/canary files preserve formal inputs; retain the original Synthea export separately if regenerating data. Restore exact run directories for report-only reproduction. For training and analysis, inspect archived run configurations and scripts; do not overwrite existing frozen results.

```bash
python scripts/run_m5.py
python scripts/analyze_m4.py
python scripts/m4_supplement.py
python scripts/calibrate.py
python scripts/replay_policies.py
python scripts/analyze_rq1.py
python scripts/gate_v2.py --stage calibrate
python scripts/gate_v2.py --stage evaluate
python scripts/analyze_rq1_v2.py
python scripts/run_m9.py --stage full
python scripts/run_m9.py --stage attack
python scripts/verify_decision.py
python scripts/make_report.py
```

For reporting only, restore existing outputs and run the final command; no GPU needed. Exact regeneration of stochastic GPU results may differ by software/hardware. M11 does not change thresholds or rerun attacks.
""",encoding="utf-8")
    files=[p for p in sorted(dest.rglob("*")) if p.is_file()]
    (dest/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(dest)}\n" for p in files))
    print(f"M11 COMPLETE: {dest}; {len(files)} files; 30/30 recorded decisions PASS")
    if not args.pilot_dir: print("OUTSTANDING: original Qwen 0.5B pilot and independent human verification")
if __name__=="__main__":
    main()
