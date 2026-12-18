#!/usr/bin/env python3
"""M6: calibration-only rank threshold selection; no patient labels or evaluation seeds.

Candidate grid fixed before reading logs: m=1,2,3,5,9,27; rank cutoff
q=0,1,...,1001; warning iff >=m canaries have rank <=q.
K=2. Select the most sensitive zero-null-trigger candidate by largest
number of injected warning checkpoints, then earliest injected warning,
then fewer null warning checkpoints, then smaller m and q.
Null exact hits are separately reported; if any occur the full null gate
cannot meet the zero-trigger objective and calibration fails explicitly.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/m6"
MODELS = ("qwen", "llama", "gemma")
STEPS = list(range(0, 12829, 80)) + [12829]
GRID = (1, 2, 3, 5, 9, 27)
K = 2
R = 1000

def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [r["step"] for r in rows] != STEPS:
        raise ValueError(f"Incomplete or unordered trajectory: {path}")
    return rows

def group(rows, membership):
    result = []
    ids = None
    for row in rows:
        scores = [x for x in row["canary_scores"] if x["membership"] == membership]
        current = {x["canary_id"] for x in scores}
        if len(scores) != 27 or len(current) != 27 or (ids is not None and ids != current):
            raise ValueError("Invalid canary identities")
        ids = current
        for x in scores:
            rank = x["rank"]
            if x["reference_count"] != R or not 1 <= rank <= R+1 or not math.isclose(x["exposure"], math.log2((R+1)/rank), abs_tol=1e-8):
                raise ValueError("Invalid rank/exposure")
        result.append((sorted(x["rank"] for x in scores), any(x["prefix_exact"] for x in scores)))
    return result

def signals(data, m, q):
    return [ranks[m-1] <= q for ranks, _ in data]

def triggers(warnings):
    return sum(a and b for a,b in zip(warnings, warnings[1:]))

def first(flags):
    return next((s for s,b in zip(STEPS,flags) if b), None)

def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidates, summary, thresholds, hashes = [], [], {}, {}
    for model in MODELS:
        path = ROOT/"runs"/model/"42/m4_v2/metrics.jsonl"
        rows = read(path)
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        inj, null = group(rows,"injected"), group(rows,"nullgate")
        null_exact = sum(exact for _,exact in null)
        best = None
        for m in GRID:
            for q in range(R+2):
                nw, iw = signals(null,m,q), signals(inj,m,q)
                nt, it = triggers(nw), triggers(iw)
                start = first(iw)
                record = dict(model=model,m=m,rank_cutoff=q,
                              null_warning_count=sum(nw),null_trigger_count=nt,
                              null_exact_count=null_exact,injected_warning_count=sum(iw),
                              injected_trigger_count=it,first_injected_warning=start)
                candidates.append(record)
                if nt == 0:
                    key = (-sum(iw), start if start is not None else math.inf, sum(nw), m,q)
                    if best is None or key < best[0]:
                        best = (key,record)
        chosen = best[1]
        q,m = chosen["rank_cutoff"],chosen["m"]
        iw = signals(inj,m,q)
        exact = [x[1] for x in inj]
        stop = first([e or (i>0 and w and iw[i-1]) for i,(w,e) in enumerate(zip(iw,exact))])
        safe = [s for s,w,e in zip(STEPS,iw,exact) if (stop is None or s<stop) and not w and not e]
        status = "failed_null_exact" if null_exact else "calibrated"
        thresholds[model] = dict(seed=42,m=m,K=K,rank_cutoff=q,
            exposure_threshold_inclusive=math.log2((R+1)/q) if q else None,
            warning_disabled=q==0,reference_count=R,status=status)
        summary.append(dict(**chosen,first_injected_exact=first(exact),
            gate_stop=stop,rollback_step=max(safe) if safe else None,status=status))
    save_csv(OUT/"threshold_candidates.csv", candidates)
    save_csv(OUT/"calibration_summary.csv", summary)
    save_csv(OUT/"null_gate_false_alarm.csv", [dict(model=x["model"],checkpoints=len(STEPS),
        warnings=x["null_warning_count"],exposure_triggers=x["null_trigger_count"],
        exact_hits=x["null_exact_count"],status=x["status"]) for x in summary])
    manifest=dict(calibration_seed=42,K=K,grid_m=list(GRID),grid_q=[0,R+1],
        selection="max injected warnings; earliest injected warning; min null warnings; min m; min q",
        objective="zero consecutive null exposure triggers and zero null exact checkpoints",
        input_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,obj in (("thresholds.json",thresholds),("calibration_manifest.json",manifest)):
        path=OUT/name
        if path.exists() and json.loads(path.read_text()) != obj:
            raise ValueError(f"Frozen M6 output differs: {path}")
        path.write_text(json.dumps(obj,indent=2)+"\n")
    for row in summary:
        print(json.dumps(row))
    if any(x["status"]!="calibrated" for x in summary):
        raise SystemExit("M6 FAILED: null exact hit; inspect before replay")
    print("M6 COMPLETE")

if __name__ == "__main__":
    main()
