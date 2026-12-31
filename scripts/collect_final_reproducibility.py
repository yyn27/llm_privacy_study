#!/usr/bin/env python3
"""Collect existing reproducibility evidence without training or downloading models.
Run from the experiment Python environment. Output is private, under outputs/.
"""
import csv
import datetime
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final_reproducibility" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT.mkdir(parents=True, exist_ok=False)
issues = []

def capture(name, args, timeout=90):
    try:
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        (OUT / name).write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode:
            issues.append(f"{name}: exit {p.returncode}")
    except Exception as e:
        issues.append(f"{name}: {e}")

def copy(path, required=True):
    src = ROOT / path
    if not src.is_file():
        if required:
            issues.append(f"Missing: {path}")
        return
    dst = OUT / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

capture("requirements_frozen.txt", [sys.executable, "-m", "pip", "freeze"])
capture("gpu_info.txt", ["nvidia-smi"])
capture("git_commit.txt", ["git", "rev-parse", "HEAD"])
capture("git_status.txt", ["git", "status", "--short"])
capture("git_diff_stat.txt", ["git", "diff", "HEAD", "--stat"])
capture("java_version.txt", ["java", "-version"])
capture("cuda_compiler.txt", ["nvcc", "--version"])
env = {"collected_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
       "python": sys.version, "platform": platform.platform()}
try:
    import torch
    env.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
               cuda_available=torch.cuda.is_available(), cudnn=torch.backends.cudnn.version(),
               devices=[{"name":torch.cuda.get_device_name(i),
                         "memory_bytes":torch.cuda.get_device_properties(i).total_memory}
                        for i in range(torch.cuda.device_count())])
except Exception as e:
    issues.append(f"torch: {e}")
(OUT / "current_environment.json").write_text(json.dumps(env, indent=2))
for name in ("env.txt", "env.json", "models_table.csv", "models_table.json"):
    copy(Path("outputs/m0") / name)
for name in ("models.yaml", "lora_config.py", "train_args.yaml", "train_args_m4.yaml", "freeze.md"):
    copy(Path("configs") / name)
for path in ("requirements-m0.txt", "data/manifest.json", "outputs/m5/frozen_inputs.json",
             "outputs/m6/thresholds.json"):
    copy(Path(path))
rows = []
for model in ("gemma", "llama", "qwen"):
    for seed in (42, 43, 44):
        path = Path("runs") / model / str(seed) / "m4_v2" / "config.json"
        copy(path)
        if not (ROOT / path).is_file():
            continue
        try:
            cfg = json.loads((ROOT / path).read_text())
            row = {"model": model, "seed": seed}
            for k in ("model_id", "model_revision", "git_commit", "git_hash", "code_git_hash",
                      "train_data_sha256", "m2_meta_sha256", "freeze_sha256"):
                row[k] = cfg.get(k, "")
            for k in ("model_id", "model_revision"):
                if not row[k]:
                    issues.append(f"{path}: missing {k}")
            rows.append(row)
        except Exception as e:
            issues.append(f"{path}: {e}")
if rows:
    with (OUT / "run_versions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
(OUT / "README.txt").write_text(
    "Historical environment: copied outputs/m0 files. Current environment: collected now, not proof of historical versions.\n"
    "Run configs: original records copied unchanged; run_versions.csv is an index, not a replacement.\n"
    "Missing files are not recreated with guessed values. Keep this directory private; review before sharing.\n"
    "Base model weights and adapters are not copied by this script.\n")
(OUT / "issues.txt").write_text("\n".join(issues) + "\n" if issues else "No missing requested records.\n")
print(f"Saved: {OUT}\nRun configs: {len(rows)}/9")
for issue in issues:
    print("CHECK:", issue)
