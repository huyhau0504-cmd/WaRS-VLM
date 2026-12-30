"""Phân đoạn nước / trời / vật cản bằng toàn bộ VLM (Qwen3-VL-8B): mô hình SINH lưới nhãn dạng chữ, tinh chỉnh QLoRA
ở các lớp cuối của mô hình ngôn ngữ trên MaSTr1325. Đầu ra là mask màu MODS, chấm bằng tools/eval_mods.py (toolkit MODS chính thức) như mạng phân đoạn chuyên dụng.

    # huấn luyện (GPU, ~4-bit NF4) → <out>/adapter_best, <out>/train_log.csv
    python tools/vlm_seg.py train --mastr-root /kaggle/input/.../mastr1325 --out runs/vlmseg_qwen3vl8b
    # dự đoán tập con MODS → <out>/mods/<seq>/<khung>.png (mask màu MODS) + <out>/timing.json
    python tools/vlm_seg.py predict --adapter runs/vlmseg_qwen3vl8b/adapter_best --mods-root <mods> \
        --sequences-file configs/mods_vlm_subset.txt --out runs/vlmseg_qwen3vl8b
    # thử pipeline không cần GPU/mô hình thật (mô hình Qwen3-VL tí hon khởi tạo ngẫu nhiên)
    python tools/vlm_seg.py selftest --processor <thư mục processor Qwen3-VL>

Định dạng câu trả lời: GRID_H dòng, mỗi dòng là các đoạn liên tiếp "<lớp> <số ô>" từ trái sang phải, tổng GRID_W ô,
vd "sky 12, obstacle 3, water 17". Dùng tên lớp bằng chữ (mô hình đã biết nghĩa) và mã hóa theo đoạn để mỗi token mang
thông tin: với lưới chữ số (bản trước), ~95% chữ số trùng chữ số đứng trước nên mô hình học lối tắt chép lại và sụp về
một lớp. Loss có trọng số --change-weight cho các dòng khác dòng phía trên (chỗ đổi lớp theo chiều dọc). Ảnh đưa vào mô hình là 384×512 (bội số 32 → lưới
token ảnh 12×16 của Qwen3-VL, patch 16 gộp 2×2). Nhãn lưới = lớp chiếm đa số trong ô (bỏ qua pixel không xác định).
LoRA chỉ gắn vào --lora-layers lớp cuối của mô hình ngôn ngữ (attention + MLP); ViT, bộ gộp và các lớp khác đóng băng.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlmseg import MODS_COLORS  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
IMG_H, IMG_W = 384, 512
GRID_H, GRID_W = 24, 32
PIXELS = {"shortest_edge": IMG_H * IMG_W, "longest_edge": IMG_H * IMG_W}  # tổng số pixel ảnh vào mô hình (giữ 384×512)
NAMES = ("obstacle", "water", "sky")  # mã lớp 0, 1, 2
PROMPT = ""


def set_grid(gh, gw):
    """Đặt kích thước lưới nhãn (mặc định 24×32; 12×16 = trùng lưới token ảnh của Qwen3-VL ở ảnh 384×512)."""
    global GRID_H, GRID_W, PROMPT
    GRID_H, GRID_W = gh, gw
    PROMPT = (
          f"This image was taken from the bow of an unmanned surface vehicle. Divide it into a grid of {GRID_H} rows "
          f"and {GRID_W} columns. For each row, from top to bottom, list the runs of cells from left to right as "
          f"'<class> <count>', where class is sky, water or obstacle (anything that is not water or sky). "
          f"Answer with exactly {GRID_H} lines; the counts on each line sum to {GRID_W}.")


set_grid(GRID_H, GRID_W)
MAX_NEW = 640  # token tối đa của câu trả lời (thường ~150–300)


# ---------------------------------------------------------------- lưới nhãn
def mask_to_grid(mask, gh=None, gw=None):
    """Mask mã lớp (0/1/2, khác = bỏ qua) → lưới gh×gw theo đa số trong từng ô; ô toàn pixel bỏ qua → 1 (nước)."""
    gh, gw = gh or GRID_H, gw or GRID_W
    h, w = mask.shape
    grid = np.ones((gh, gw), np.uint8)
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    for i in range(gh):
        for j in range(gw):
            cell = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            cnt = np.bincount(cell[cell < 3].ravel(), minlength=3)
            if cnt.sum():
                grid[i, j] = int(cnt.argmax())
    return grid


def row_to_text(row):
    runs, j = [], 0
    while j < len(row):
        k = j
        while k < len(row) and row[k] == row[j]:
            k += 1
        runs.append(f"{NAMES[int(row[j])]} {k - j}")
        j = k
    return ", ".join(runs)


def grid_to_text(grid):
    return "\n".join(row_to_text(r) for r in grid)


def text_to_grid(text, gh=None, gw=None):
    """Câu trả lời → lưới gh×gw. Dòng tổng số ô khác gw được cắt hoặc kéo dài bằng lớp cuối; thiếu dòng → lặp dòng
    cuối; không đọc được gì → toàn nước. Trả (lưới, số dòng có tổng đúng gw)."""
    gh, gw = gh or GRID_H, gw or GRID_W
    rows, ok = [], 0
    for ln in text.strip().splitlines():
        runs = [(NAMES.index(c), int(n)) for c, n in re.findall(r"(obstacle|water|sky)\s*(\d+)", ln.lower())]
        if not runs:
            continue
        r = [c for c, n in runs for _ in range(min(n, gw))]
        ok += sum(n for _, n in runs) == gw and len(rows) < gh
        rows.append((r + [r[-1]] * gw)[:gw])
    if not rows:
        return np.ones((gh, gw), np.uint8), 0
    out = rows[:gh]
    while len(out) < gh:
        out.append(list(out[-1]))
    return np.array(out, np.uint8), ok


def grid_to_mask(grid, h, w):
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- dữ liệu
def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def mastr_items(root, split):
    """[(ảnh, mask)] của MaSTr1325 theo danh sách configs/mastr1325/<split>_images.txt (1299 train / 26 val)."""
    root = Path(root)
    names = (Path(__file__).resolve().parents[1] / f"configs/mastr1325/{split}_images.txt").read_text().split()
    img_dir = next(d for d in [root / "images", root / "MaSTr1325_images_512x384"] if d.exists())
    msk_dir = next(d for d in [root / "masks", root / "MaSTr1325_masks_512x384"] if d.exists())
    return [(img_dir / f"{n}.jpg", msk_dir / f"{n}m.png") for n in names]


def mods_frames(root, seq_ids):
    root = Path(root)
    seqs = json.loads((root / "mods.json").read_text())["dataset"]["sequences"]
    out = []
    for i in seq_ids:
        name = seqs[i - 1]["path"].strip("/").split("/")[0]
        for f in seqs[i - 1]["frames"]:
            out.append((name, Path(f["image_file_name"]).stem, root / "sequences" / name / "frames" / f["image_file_name"]))
    return out


# ---------------------------------------------------------------- mô hình
def load_model(model_id, adapter=None, lora_layers=2, lora_r=16, lora_alpha=None, lora_merger=False, four_bit=True,
               vit_fp16=False, device_map=None):
    """vit_fp16: chỉ nén 4-bit mô hình ngôn ngữ; ViT và bộ gộp token ảnh giữ FP16 (mặc định bitsandbytes nén mọi Linear
    trừ lm_head)."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    kw = {"dtype": torch.float16, "device_map": device_map or {"": 0}}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_use_double_quant=True,
                                                       llm_int8_skip_modules=["model.visual", "lm_head"] if vit_fp16 else None)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(model_id, size=PIXELS)
    return attach_lora(model, adapter, lora_layers, lora_r, lora_alpha, lora_merger), processor


def attach_lora(model, adapter=None, lora_layers=2, lora_r=16, lora_alpha=None, lora_merger=False):
    """LoRA ở lora_layers lớp cuối của mô hình ngôn ngữ (≥ số lớp = toàn bộ); lora_merger thêm bộ gộp token ảnh
    (merger chính + các deepstack merger, mỗi cái 2 lớp Linear)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    if adapter:
        return PeftModel.from_pretrained(model, adapter, is_trainable=False)
    n = model.config.text_config.num_hidden_layers
    layers = "|".join(str(i) for i in range(max(0, n - lora_layers), n))
    target = rf".*language_model\.layers\.({layers})\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    if lora_merger:
        target = rf"({target}|.*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc(1|2))"
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha or lora_r, lora_dropout=0.05, target_modules=target, bias="none")
    model = get_peft_model(model, cfg)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not names:
        raise SystemExit(f"LoRA không gắn được vào lớp nào (mẫu {target})")
    return model


def build_messages(answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def encode_train(processor, img, grid, change_weight=1.0):
    """Ảnh + lưới nhãn → input của mô hình, số token câu trả lời (chỉ tính loss trên phần đó) và trọng số loss từng
    token câu trả lời: dòng khác dòng phía trên (và dòng đầu) nhân change_weight, phần còn lại 1."""
    tok = processor.tokenizer
    prompt = processor.apply_chat_template(build_messages(), tokenize=False, add_generation_prompt=True)
    answer = grid_to_text(grid)
    enc = processor(text=[prompt + answer + "<|im_end|>"], images=[img], return_tensors="pt")
    weights = []
    for i, row in enumerate(grid):  # mỗi dòng tách token riêng (kèm "\n"); chữ cái đầu dòng không dính token trước
        n = len(tok(row_to_text(row) + ("\n" if i + 1 < len(grid) else ""), add_special_tokens=False)["input_ids"])
        weights += [change_weight if i == 0 or (row != grid[i - 1]).any() else 1.0] * n
    weights.append(1.0)  # <|im_end|>
    n_ans = len(tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"])
    if n_ans != len(weights):
        raise ValueError(f"tách token theo dòng không khớp cả câu: {len(weights)} ≠ {n_ans}")
    return enc, n_ans, weights


# ---------------------------------------------------------------- huấn luyện
def train(a):
    import torch
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_grid(*a.grid)
    model, processor = load_model(a.model, lora_layers=a.lora_layers, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
                                  lora_merger=a.lora_merger, vit_fp16=a.vit_fp16)
    if a.vit_fp16:
        q = [n for n, m in model.named_modules() if "visual" in n and m.__class__.__name__ == "Linear4bit"]
        if q:
            raise SystemExit(f"{len(q)} lớp Linear của ViT vẫn bị nén 4-bit (vd {q[0]}): kiểm tra llm_int8_skip_modules")
        print("ViT và bộ gộp token ảnh: FP16", flush=True)
    meta = {"grid": [GRID_H, GRID_W], "vit_fp16": a.vit_fp16}  # predict đọc lại để dựng đúng lưới và cách nạp
    if a.grad_ckpt:  # chỉ lưu đầu vào mỗi lớp, tính lại khi lan truyền ngược (cần khi LoRA ở mọi lớp trên T4 16 GB)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    train_items, val_items = mastr_items(a.mastr_root, "train"), mastr_items(a.mastr_root, "val")
    if a.limit:
        train_items, val_items = train_items[:a.limit], val_items[:max(2, a.limit // 4)]
    params = [p for p in model.parameters() if p.requires_grad]
    print("kiểu dữ liệu tham số LoRA:", {str(p.dtype) for p in params}, flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(train_items) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dev = next(p.device for p in params)
    log_path = out / "train_log.csv"
    best, t0, step, skipped, bad_run = -1.0, time.time(), 0, 0, 0
    recent = []  # loss của các ảnh gần nhất (để in và để phát hiện loss tăng vọt)
    for epoch in range(a.epochs):
        model.train()
        random.shuffle(train_items)
        tot, n = 0.0, 0
        for k, (ip, mp) in enumerate(train_items):
            img = cv2.resize(read_rgb(ip), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            msk = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
            if random.random() < 0.5:  # lật ngang (augmentation duy nhất, áp cho cả nhãn)
                img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
            enc, n_ans, wts = encode_train(processor, img, mask_to_grid(msk), a.change_weight)
            enc = {k2: v.to(dev) for k2, v in enc.items()}
            ids = enc["input_ids"]
            # chỉ tính logits ở n_ans+1 vị trí cuối (câu trả lời) → tiết kiệm bộ nhớ (vocab 152k)
            res = model(**enc, logits_to_keep=n_ans + 1)
            logits = res.logits[:, :-1].float()
            target = ids[:, -n_ans:]
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                                   reduction="none")
            wts = torch.tensor(wts, device=dev)
            loss = (ce * wts).sum() / wts.sum()
            lv = loss.item()
            # bỏ ảnh có loss không hữu hạn hoặc tăng vọt (> 5 lần trung vị 200 ảnh gần nhất) — chống phân kỳ ở FP16
            ref = float(np.median(recent[-200:])) if len(recent) >= 50 else None
            if not math.isfinite(lv) or (ref is not None and lv > 5 * ref + 0.05):
                skipped += 1
                bad_run += 1
                if bad_run >= 50:
                    raise SystemExit(f"dừng: 50 ảnh liên tiếp có loss bất thường (loss {lv:.3f}, trung vị {ref})")
                continue
            bad_run = 0
            (loss / a.accum).backward()
            recent.append(lv)
            tot, n = tot + lv, n + 1
            if (k + 1) % a.accum == 0 or k + 1 == len(train_items):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if k % 100 == 0:
                print(f"epoch {epoch} {k}/{len(train_items)} loss 100 ảnh gần nhất {np.mean(recent[-100:]):.4f} "
                      f"· lr {sched.get_last_lr()[0]:.2e} · bỏ qua {skipped} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if a.time_limit_h and time.time() - t0 > a.time_limit_h * 3600:
                break
        acc, miou, frac, sample = evaluate_grid(model, processor, val_items)
        row = {"epoch": epoch, "loss": tot / max(n, 1), "val_cell_acc": acc, "val_cell_miou": miou,
               "pred_obstacle": frac[0], "pred_water": frac[1], "pred_sky": frac[2], "skipped": skipped,
               "time_min": (time.time() - t0) / 60}
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        print("câu trả lời mẫu (val, 3 dòng đầu):\n" + "\n".join(sample.splitlines()[:3]), flush=True)
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        model.save_pretrained(out / "adapter_last")
        (out / "adapter_last" / "vlmseg.json").write_text(json.dumps(meta))
        if miou > best:
            best = miou
            model.save_pretrained(out / "adapter_best")
            (out / "adapter_best" / "vlmseg.json").write_text(json.dumps(meta))
        if a.time_limit_h and time.time() - t0 > a.time_limit_h * 3600:
            print("dừng vì hết thời gian", flush=True)
            break
    (out / "train_info.json").write_text(json.dumps({"model": a.model, "lora_layers": a.lora_layers,
                                                     "lora_merger": a.lora_merger, "grad_ckpt": a.grad_ckpt,
                                                     "vit_fp16": a.vit_fp16, "lora_r": a.lora_r,
                                                     "lora_alpha": a.lora_alpha or a.lora_r, "warmup": a.warmup,
                                                     "change_weight": a.change_weight, "format": "runs",
                                                     "epochs": a.epochs, "lr": a.lr, "accum": a.accum, "skipped": skipped,
                                                     "best_val_cell_miou": best, "grid": [GRID_H, GRID_W],
                                                     "minutes": (time.time() - t0) / 60}, indent=1))


def generate(model, processor, imgs, max_new=None):
    import torch
    prompt = processor.apply_chat_template(build_messages(), tokenize=False, add_generation_prompt=True)
    processor.tokenizer.padding_side = "left"
    enc = processor(text=[prompt] * len(imgs), images=list(imgs), return_tensors="pt", padding=True)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new or MAX_NEW, do_sample=False,
                             use_cache=True)
    return processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate_grid(model, processor, items, batch=8):
    """Độ chính xác, mIoU trên ô lưới (val MaSTr1325), tỉ lệ từng lớp dự đoán và một câu trả lời mẫu — để chọn
    checkpoint và phát hiện sớm việc mô hình sụp về một lớp."""
    model.eval()
    conf = np.zeros((3, 3), np.int64)
    sample = ""
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        imgs = [cv2.resize(read_rgb(ip), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA) for ip, _ in chunk]
        for (ip, mp), txt in zip(chunk, generate(model, processor, imgs)):
            gt = mask_to_grid(cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (IMG_W, IMG_H),
                                         interpolation=cv2.INTER_NEAREST))
            pr, _ = text_to_grid(txt)
            conf += np.bincount(gt.ravel() * 3 + pr.ravel(), minlength=9).reshape(3, 3)
            sample = sample or txt
    iou = np.diag(conf) / np.maximum(conf.sum(0) + conf.sum(1) - np.diag(conf), 1)
    frac = conf.sum(0) / max(conf.sum(), 1)
    return float(np.diag(conf).sum() / max(conf.sum(), 1)), float(iou.mean()), [float(x) for x in frac], sample


# ---------------------------------------------------------------- dự đoán
def predict(a):
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_p = Path(a.adapter) / "vlmseg.json"  # adapter cũ (V5, V6) không có file này: lưới 24×32, ViT 4-bit
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"grid": [24, 32], "vit_fp16": False}
    set_grid(*meta["grid"])
    print("lưới", meta["grid"], "· ViT FP16" if meta["vit_fp16"] else "· ViT 4-bit", flush=True)
    model, processor = load_model(a.model, adapter=a.adapter, vit_fp16=meta["vit_fp16"])
    model.eval()
    if a.mods_root:
        seq_ids = [int(x) for x in Path(a.sequences_file).read_text().split()]
        frames = mods_frames(a.mods_root, seq_ids)
    else:
        frames = [("images", p.stem, p) for p in sorted(Path(a.images).iterdir()) if p.suffix.lower() in (".jpg", ".png")]
    frames = frames[a.shard::a.num_shards][:a.limit]
    raw = open(out / f"raw_{a.shard}.jsonl", "a")
    stats = {"rows_ok": 0, "frames": 0}
    t_batch = []
    todo = [f for f in frames if not (out / "masks" / f[0] / f"{f[1]}.png").exists()]
    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        imgs0 = [read_rgb(p) for _, _, p in chunk]
        imgs = [cv2.resize(im, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA) for im in imgs0]
        torch.cuda.synchronize()
        t = time.time()
        texts = generate(model, processor, imgs)
        torch.cuda.synchronize()
        t_batch.append((time.time() - t) / len(chunk))
        for (seq, stem, _), im0, txt in zip(chunk, imgs0, texts):
            grid, ok = text_to_grid(txt)
            stats["rows_ok"] += ok
            stats["frames"] += 1
            cls = grid_to_mask(grid, im0.shape[0], im0.shape[1])
            p = out / "masks" / seq / f"{stem}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(MODS_COLORS[cls], cv2.COLOR_RGB2BGR) if a.mods_root else cls)
            raw.write(json.dumps({"frame": f"{seq}/{stem}", "text": txt}) + "\n")
        if s // a.batch % 10 == 0:
            print(f"{s + len(chunk)}/{len(todo)} khung · {np.median(t_batch):.2f} s/ảnh (lô {a.batch})", flush=True)
    # thời gian một ảnh khi chạy đơn lẻ (như trên thuyền): lô 1, vài khung đầu
    single = []
    for _, _, p in frames[:a.time_n]:
        im = cv2.resize(read_rgb(p), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        torch.cuda.synchronize()
        t = time.time()
        generate(model, processor, [im])
        torch.cuda.synchronize()
        single.append(time.time() - t)
    (out / f"timing_{a.shard}.json").write_text(json.dumps({
        "device": torch.cuda.get_device_name(0), "batch": a.batch,
        "seconds_per_image_batched": t_batch, "seconds_per_image_single": single,
        "rows_ok_fraction": stats["rows_ok"] / max(stats["frames"] * GRID_H, 1)}, indent=1))
    print(f"Xong {stats['frames']} khung → {out / 'masks'}; một ảnh đơn lẻ: {np.median(single) if single else 0:.1f} s")


# ---------------------------------------------------------------- tự kiểm tra (CPU, mô hình tí hon ngẫu nhiên)
def selftest(a):
    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    g = np.random.default_rng(0).integers(0, 3, (GRID_H, GRID_W)).astype(np.uint8)
    assert (text_to_grid(grid_to_text(g))[0] == g).all() and text_to_grid(grid_to_text(g))[1] == GRID_H
    bad, ok = text_to_grid("sky 40\nsky 10, Water 5\n\nobstacle 2 water 30")  # thừa/thiếu ô, viết hoa, thiếu dấu phẩy
    assert ok == 1 and (bad[0] == 2).all() and (bad[1, 10:] == 1).all() and bad[2, 1] == 0 and (bad[3:] == bad[2]).all()
    m = np.full((IMG_H, IMG_W), 2, np.uint8)
    m[200:] = 1
    m[250:300, 100:200] = 0
    m[:5] = 4
    gr = mask_to_grid(m)
    assert gr[0, 0] == 2 and gr[-1, -1] == 1 and gr[17, 8] == 0, gr
    processor = AutoProcessor.from_pretrained(a.processor, size=PIXELS)
    print("ví dụ câu trả lời:", grid_to_text(gr).splitlines()[16:19])
    set_grid(12, 16)
    g2 = mask_to_grid(m)
    assert g2.shape == (12, 16) and g2[0, 0] == 2 and g2[-1, -1] == 1 and (text_to_grid(grid_to_text(g2))[0] == g2).all()
    assert "12 rows" in PROMPT and "sum to 16" in PROMPT
    print("lưới 12×16:", grid_to_text(g2).splitlines()[7:10])
    set_grid(24, 32)
    cfg = AutoConfig.from_pretrained(a.processor)
    t, v = cfg.text_config, cfg.vision_config
    t.num_hidden_layers, t.hidden_size, t.intermediate_size = 4, 64, 128
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
    t.rope_scaling = dict(t.rope_scaling or {}, mrope_section=[2, 3, 3])
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 3, 32, 64, 2, 64
    v.deepstack_visual_indexes = [0, 1]
    model = Qwen3VLForConditionalGeneration(cfg).float()
    model = attach_lora(model, lora_layers=2, lora_r=4)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    print("tham số LoRA:", len(names), names[:2])
    assert all(re.search(r"layers\.(2|3)\.", n) for n in names)
    full = attach_lora(Qwen3VLForConditionalGeneration(cfg).float(), lora_layers=99, lora_r=4, lora_merger=True)
    fn = [n for n, p in full.named_parameters() if p.requires_grad]
    assert {int(x) for x in re.findall(r"language_model\.layers\.(\d+)\.", " ".join(fn))} == set(range(4))
    assert sum("merger" in n for n in fn) == 2 * 2 * (1 + len(v.deepstack_visual_indexes)), fn
    print("LoRA toàn bộ + merger:", len(fn), "tensor")
    img = np.random.default_rng(1).integers(0, 255, (IMG_H, IMG_W, 3)).astype(np.uint8)
    enc, n_ans, wts = encode_train(processor, img, gr, 3.0)
    print("token câu trả lời:", n_ans, "· trọng số 3:", sum(w == 3.0 for w in wts))
    print("grid token ảnh:", enc["image_grid_thw"].tolist(), "tổng token:", enc["input_ids"].shape[1], "câu trả lời:", n_ans)
    assert enc["image_grid_thw"].tolist() == [[1, IMG_H // 16, IMG_W // 16]]
    assert enc["input_ids"][0, -n_ans:].tolist() == processor.tokenizer(grid_to_text(gr) + "<|im_end|>",
                                                                        add_special_tokens=False)["input_ids"]
    res = model(**enc, logits_to_keep=n_ans + 1)
    loss = torch.nn.functional.cross_entropy(res.logits[:, :-1].reshape(-1, res.logits.shape[-1]),
                                             enc["input_ids"][:, -n_ans:].reshape(-1))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    txt = generate(model, processor, [img, img], max_new=12)
    print("loss", round(loss.item(), 3), "| sinh thử:", [t_[:20] for t_ in txt])
    print("SELFTEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mastr-root", required=True)
    t.add_argument("--model", default=MODEL_ID)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--warmup", type=int, default=50, help="số bước cập nhật tăng dần tốc độ học")
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lora-layers", type=int, default=4, help="số lớp cuối của mô hình ngôn ngữ có LoRA (36 = toàn bộ)")
    t.add_argument("--lora-merger", action="store_true", help="gắn thêm LoRA vào bộ gộp token ảnh (merger)")
    t.add_argument("--change-weight", type=float, default=3.0, help="trọng số loss của dòng khác dòng phía trên")
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, help="mặc định bằng --lora-r (hệ số LoRA = 1)")
    t.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (giảm bộ nhớ, chậm hơn ~30 %%)")
    t.add_argument("--grid", type=int, nargs=2, default=[24, 32], metavar=("H", "W"), help="kích thước lưới nhãn")
    t.add_argument("--vit-fp16", action="store_true", help="không nén ViT và bộ gộp token ảnh (chỉ nén mô hình ngôn ngữ)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int)
    t.add_argument("--time-limit-h", type=float)
    p = sub.add_parser("predict")
    p.add_argument("--adapter", required=True)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--mods-root")
    p.add_argument("--sequences-file", default="configs/mods_vlm_subset.txt")
    p.add_argument("--images")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--time-n", type=int, default=10, help="số ảnh đo thời gian khi chạy đơn lẻ (lô 1)")
    s = sub.add_parser("selftest")
    s.add_argument("--processor", required=True, help="thư mục chứa config + processor + tokenizer của Qwen3-VL")
    a = ap.parse_args()
    {"train": train, "predict": predict, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
