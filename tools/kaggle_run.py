"""Chạy toàn bộ thí nghiệm trên Kaggle (notebooks/kaggle_vlmseg.ipynb gọi script này; cấu hình ở configs/run.yaml).

    python tools/kaggle_run.py                                   # trên Kaggle: dữ liệu dưới /kaggle/input
    python tools/kaggle_run.py --input-root <dir> --work <dir>   # thử ở máy khác

Các bước: cài thư viện → tìm MaSTr1325 (theo *m.png) và tập con MODS (mods.json + sequences/) dưới --input-root →
huấn luyện QLoRA trên GPU 0 (bỏ qua nếu output version trước có runs/<name>/adapter_best, đã Add Input) → dự đoán tập
con MODS, chia đôi cho 2 GPU chạy song song. Kết quả: /kaggle/working/runs/<name>/ (adapter_best, train_log.csv,
masks/<seq>/<khung>.png, timing_*.json, raw_*.jsonl, *.log) và STATUS.json. Dòng cuối: KAGGLE_RUN_STATUS: ok|failed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def find_mastr(root):
    for mask in Path(root).rglob("*m.png"):
        img = next(Path(root).rglob(mask.name[:-5] + ".jpg"), None)
        if img is not None:
            return str(Path(os.path.commonpath([mask.parent, img.parent])))
    return None


def find_mods(root):
    for js in Path(root).rglob("mods.json"):
        if (js.parent / "sequences").is_dir():
            return str(js.parent)
    return None


def run(cmd, log, env=None):
    """Chạy lệnh, in ra màn hình và ghi log; trả mã thoát."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=ROOT)
        for line in p.stdout:
            print(f"[{Path(log).stem}] {line}", end="", flush=True)
            f.write(line)
        return p.wait()


def gpu_env(i):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--config", default=str(ROOT / "configs/run.yaml"))
    a = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(Path(a.config).read_text())
    name = cfg["name"]
    out = Path(a.work) / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    status = {"name": name, "commit": subprocess.run(["git", "log", "-1", "--format=%h %s"], cwd=ROOT,
                                                     capture_output=True, text=True).stdout.strip()}

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *cfg["pip"]], check=True)
    import torch
    n_gpu = torch.cuda.device_count()
    mastr, mods = find_mastr(a.input_root), find_mods(a.input_root)
    print(f"GPU: {n_gpu} · MaSTr1325: {mastr} · MODS: {mods}", flush=True)
    if not mastr or not mods:
        raise SystemExit("thiếu dữ liệu: cần Add Input dataset mastr1325 và mods-vlm-subset")

    prev = next((p.parent for p in Path(a.input_root).rglob(f"runs/{name}/adapter_best/adapter_config.json")), None)
    if prev is not None and not (out / "adapter_best").exists():
        shutil.copytree(prev, out / "adapter_best")
        print(f"dùng adapter của version trước: {prev}", flush=True)
    if not (out / "adapter_best").exists():
        rc = run([sys.executable, "tools/vlm_seg.py", "train", "--mastr-root", mastr, "--out", out,
                  "--time-limit-h", cfg["train_hours"], *cfg.get("train_args", [])], out / "train.log", gpu_env(0))
        status["train_returncode"] = rc
        if rc != 0 or not (out / "adapter_best").exists():
            status["status"] = "failed"
            (Path(a.work) / "STATUS.json").write_text(json.dumps(status, indent=1))
            print("KAGGLE_RUN_STATUS: failed")
            sys.exit(1)

    shards = max(1, min(n_gpu, 2))
    procs = []
    for i in range(shards):
        cmd = [sys.executable, "tools/vlm_seg.py", "predict", "--adapter", out / "adapter_best", "--mods-root", mods,
               "--sequences-file", ROOT / cfg["sequences_file"], "--out", out, "--shard", i, "--num-shards", shards,
               *cfg.get("predict_args", [])]
        log = open(out / f"predict_{i}.log", "a")
        procs.append(subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, env=gpu_env(i),
                                      cwd=ROOT))
        print("$", " ".join(str(c) for c in cmd), f"(GPU {i}, log predict_{i}.log)", flush=True)
    rcs = []
    for i, p in enumerate(procs):
        rcs.append(p.wait())
        print((out / f"predict_{i}.log").read_text()[-2000:], flush=True)
    n_masks = len(list((out / "masks").rglob("*.png")))
    status.update(predict_returncodes=rcs, masks=n_masks, hours=round((time.time() - t0) / 3600, 2),
                  status="ok" if all(r == 0 for r in rcs) else "failed")
    (Path(a.work) / "STATUS.json").write_text(json.dumps(status, indent=1))
    print(json.dumps(status, indent=1))
    print(f"KAGGLE_RUN_STATUS: {status['status']}")


if __name__ == "__main__":
    main()
