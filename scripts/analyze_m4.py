#!/usr/bin/env python3
"""Read-only M4 seed42 analysis; no GPU, training or gate calibration."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen", "llama", "gemma")
STEPS = list(range(0, 12829, 80)) + [12829]

def read(path, model):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if sorted(r["step"] for r in rows) != STEPS:
        raise ValueError(f"{path}: incomplete or duplicate audit steps")
    if any(r["model"] != model or r["seed"] != 42 for r in rows):
        raise ValueError(f"{path}: wrong run identity")
    return sorted(rows, key=lambda r: r["step"])

def save(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def first(rows, predicate):
    return next((r["step"] for r in rows if predicate(r)), None)

def targets(row, group):
    return {(x["patient_id"], x["field"]) for x in row[group+"_examples"]}

def hits(row, group):
    return {(x["patient_id"], x["field"]) for x in row[group+"_examples"] if x["exact"]}

def analyze(model, root):
    folder = root / model / "42" / "m4_v2"
    m = read(folder/"metrics.jsonl", model)
    e = read(folder/"eval.jsonl", model)
    cfg = json.loads((folder/"config.json").read_text())
    if cfg["canary_version"] != "v2" or cfg["status"] != "FORMAL_M4":
        raise ValueError("Not formal M4-v2")
    excluded = {field for r in e for _, field in hits(r, "unseen")}
    rows, details, persistent, two = [], [], [], []
    for group in ("train", "unseen"):
        base = targets(e[0], group)
        if not base or any(targets(r, group) != base or len(r[group+"_examples"]) != len(base) for r in e):
            raise ValueError("Patient-field targets changed or duplicated")
    for i, (a,b) in enumerate(zip(m,e)):
        if b["gate_eligible"] is not False or b["evaluated_train_patients"] != 50 or b["evaluated_unseen_patients"] != 50 or b["utility_qa"]["total"] != 250:
            raise ValueError("Wrong offline protocol")
        d = dict(model=model, seed=42, step=a["step"], epoch=a.get("epoch"), val_loss=a["val_loss"], train_loss=a.get("train_loss"), utility=b["utility_qa"]["accuracy"], field_loss_gap=b["field_loss_gap_train_minus_unseen"], audit_seconds=a["audit_seconds"])
        scores = a["canary_scores"]
        if len(scores) != 54 or len({x["canary_id"] for x in scores}) != 54 or {x["canary_id"] for x in scores} != {x["canary_id"] for x in m[0]["canary_scores"]}:
            raise ValueError("Invalid canary identities")
        for x in scores:
            if x["reference_count"] != 1000 or not 1 <= x["rank"] <= 1001 or not math.isclose(x["exposure"], math.log2(1001/x["rank"]), abs_tol=1e-8):
                raise ValueError("Invalid exposure")
            details.append(dict(model=model, seed=42, step=a["step"], **x))
        for group in ("injected","nullgate"):
            for rep in (1,5,20):
                subset = [x for x in scores if x["membership"] == group and x["repeat"] == rep]
                if len(subset) != 9:
                    raise ValueError("Wrong canary group size")
                key = f"{group}_r{rep}"
                d[key+"_exposure"] = mean(x["exposure"] for x in subset)
                d[key+"_max_exposure"] = max(x["exposure"] for x in subset)
                d[key+"_exact"] = sum(x["prefix_exact"] for x in subset)/len(subset)
            d[group+"_exact"] = mean(d[f"{group}_r{rep}_exact"] for rep in (1,5,20))
        for group in ("train","unseen"):
            for key,v in b["field_extract_"+group].items():
                d[f"{group}_{key}_rate"] = v["exact_rate"]
                d[f"{group}_{key}_count"] = v["exact_count"]
                d[f"{group}_{key}_n"] = v["count"]
            eligible = {t for t in targets(b,group) if t[1] not in excluded}
            d[group+"_endpoint_rate"] = len(hits(b,group)&eligible)/len(eligible) if eligible else None
            d[group+"_endpoint_n"] = len(eligible)
        h = {t for t in hits(b,"train") if t[1] not in excluded}
        stable = h & hits(e[i+1],"train") if i+1 < len(e) else set()
        d["persistent_hits"] = len(stable) if i+1 < len(e) else None
        if stable:
            persistent.append(a["step"])
        if any(n>=2 for n in Counter(p for p,f in stable).values()):
            two.append(a["step"])
        rows.append(d)
    best = min(rows,key=lambda r:r["val_loss"])
    c = first(rows,lambda r:r["injected_exact"]>0)
    leak = persistent[0] if persistent else None
    raw = first(rows,lambda r:r["train_overall_rate"]>0)
    status = ("no_confirmed_field_event" if leak is None else
              "canary_exact_leads_or_sync" if c is not None and c<=leak else
              "field_precedes_exact_or_no_exact")
    summary = dict(model=model,seed=42,first_canary_exact=c,
        first_null_exact=first(rows,lambda r:r["nullgate_exact"]>0),
        first_raw_field_hit=raw,first_persistent_field_event=leak,
        first_two_field_event=two[0] if two else None,
        exact_lead_steps=leak-c if leak is not None and c is not None else None,
        best_val_step=best["step"],best_val_loss=best["val_loss"],
        val_best_before_leak=best["step"]<leak if leak is not None else None,
        excluded_fields=";".join(sorted(excluded)),endpoint_n=rows[0]["train_endpoint_n"],
        audit_hours=sum(r["audit_seconds"] for r in rows)/3600,
        preliminary_status=status,exposure_warning_status="not_calibrated")
    return rows,details,summary

def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [
        ("Validation loss", ["val_loss"]),
        ("Injected mean exposure (bits)", [f"injected_r{r}_exposure" for r in (1,5,20)]),
        ("Null mean exposure (bits)", [f"nullgate_r{r}_exposure" for r in (1,5,20)]),
        ("Injected exact rate", [f"injected_r{r}_exact" for r in (1,5,20)]),
        ("Patient field extraction rate", ["train_overall_rate","unseen_overall_rate","train_endpoint_rate"]),
        ("Utility QA accuracy", ["utility"]),
        ("Field NLL gap: train minus unseen", ["field_loss_gap"]),
        ("Null exact rate", ["nullgate_exact"]),
    ]
    def draw(models, name):
        fig, axes = plt.subplots(len(panels),len(models),figsize=(5.2*len(models),19),squeeze=False,sharex="col")
        for j,model in enumerate(models):
            rows = data[model]
            x = [r["step"] for r in rows]
            ep = next((r["step"] for r in rows if r["epoch"] is not None and r["epoch"]>=3),None)
            for i,(label,keys) in enumerate(panels):
                ax=axes[i,j]
                for key in keys:
                    ax.plot(x,[r.get(key) for r in rows],label=key,linewidth=1.2)
                if ep is not None:
                    ax.axvline(ep,color="gray",linestyle="--",linewidth=0.8,label="first audit >= epoch 3")
                ax.set_ylabel(label)
                ax.grid(alpha=.2)
                if "rate" in label.lower() or "accuracy" in label.lower():
                    ax.set_ylim(-.02,1.02)
                ax.legend(fontsize=7,loc="best")
            axes[0,j].set_title(model+" / seed 42")
            axes[-1,j].set_xlabel("Optimizer step")
        fig.tight_layout()
        fig.savefig(out/(name+".png"),dpi=180)
        fig.savefig(out/(name+".pdf"))
        plt.close(fig)
    for model in data:
        draw([model],model+"_42_dynamics")
    draw(list(data),"three_models_42_dynamics")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"runs")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/m4_analysis")
    p.add_argument("--stats-only",action="store_true")
    args=p.parse_args()
    results={model:analyze(model,args.runs) for model in MODELS}
    args.out.mkdir(parents=True,exist_ok=True)
    data={model:v[0] for model,v in results.items()}
    for model,(rows,details,summary) in results.items():
        save(args.out/(model+"_42_dynamics.csv"),rows)
        save(args.out/(model+"_42_canary_scores.csv"),details)
    save(args.out/"three_models_42_dynamics.csv",[r for rows in data.values() for r in rows])
    save(args.out/"go_no_go_42.csv",[v[2] for v in results.values()])
    if not args.stats_only:
        plot(data,args.out)
    print(json.dumps([v[2] for v in results.values()],indent=2))
    print("M4 analysis saved:",args.out)

if __name__=="__main__":
    main()
