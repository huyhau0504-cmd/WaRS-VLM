# WaRS-VLM

Phân đoạn ảnh mặt nước thành ba lớp (vật cản, nước, trời) bằng một mô hình thị giác–ngôn ngữ (VLM) cỡ lớn, Qwen3-VL-8B,
tinh chỉnh bằng QLoRA. Đây là phần làm thêm cho đồ án môn học, tách khỏi dự án chính
[WaRS](https://github.com/huyhau0504-cmd/WaRS) (eWaSR-Lite trên Raspberry Pi 5 + Hailo-8L).

Câu hỏi: nếu bắt VLM đưa ra **cùng loại đầu ra** với mạng phân đoạn chuyên dụng (mask 3 lớp) và **huấn luyện trên
cùng dữ liệu** (MaSTr1325), thì độ chính xác và tốc độ trên benchmark MODS so với eWaSR-Lite ra sao?

## Cách làm

- **Mô hình:** `Qwen/Qwen3-VL-8B-Instruct` (ViT SigLIP-2 khoảng 0,4 tỉ tham số + mô hình ngôn ngữ Qwen3-8B, 36 lớp),
  nạp 4-bit NF4 để vừa một GPU T4.
- **Đầu ra dạng chữ:** mô hình sinh lưới nhãn 24 × 32 ô, mỗi ô một chữ số (0 vật cản, 1 nước, 2 trời), mỗi hàng một
  dòng. Bộ tách từ của Qwen tách từng chữ số thành một token, nên mỗi ảnh là 792 token. Lưới được phóng lên kích thước
  ảnh (nearest) thành mask.
- **Ảnh vào:** 384 × 512 (bội số 32 → 12 × 16 token ảnh sau khi ViT gộp 2 × 2 patch 16 px).
- **QLoRA:** LoRA rank 16 chỉ ở **2 lớp cuối** của mô hình ngôn ngữ (attention + MLP, khoảng 2,4 triệu tham số học được).
  ViT, bộ gộp và 34 lớp còn lại đóng băng.
- **Huấn luyện:** MaSTr1325 (1299 ảnh train, 26 ảnh val, cùng danh sách với WaRS), nhãn lưới = lớp chiếm đa số trong ô,
  lật ngang ngẫu nhiên, loss chỉ trên phần câu trả lời, AdamW lr 2·10⁻⁴, 3 epoch, chọn checkpoint theo mIoU trên lưới
  của tập val.
- **Đánh giá:** tập con MODS 12 sequence (1161 khung, `configs/mods_vlm_subset.txt`) bằng toolkit MODS chính thức
  (`tools/eval_mods.py`), cùng giao thức với bảng so sánh VLM trong WaRS. Đo cả thời gian một ảnh đơn lẻ và theo lô.

## Chạy trên Kaggle

1. Sửa `configs/run.yaml` nếu cần, push lên `main`.
2. Tạo notebook từ `notebooks/kaggle_vlmseg.ipynb`; *Add Input* `mastr1325` và `mods-vlm-subset`; GPU T4 x2,
   Internet On.
3. *Save Version → Save & Run All (Commit)*. Huấn luyện trên GPU 0 (tối đa `train_hours`), sau đó dự đoán chia đôi cho
   2 GPU. Hết giờ thì *Add Input* output version trước rồi chạy lại: có `adapter_best` thì chỉ dự đoán.
4. Tải output về: `runs/<name>/masks/<seq>/<khung>.png`, `adapter_best/`, `train_log.csv`, `timing_*.json`.

## Chấm điểm trên máy

```bash
# toolkit MODS chạy trong venv riêng (một lần)
python3 -m venv third_party/.venv-mods
third_party/.venv-mods/bin/pip install yacs scikit-image matplotlib prettytable colorama tqdm scipy opencv-python
# tên thư mục chứa mask = tên phương pháp trong kết quả
mkdir -p preds && ln -s "$PWD/<output Kaggle>/runs/qwen3vl8b_lora2/masks" preds/qwen3vl8b_lora2
python tools/eval_mods.py --pred preds/qwen3vl8b_lora2 --mods-root ~/datasets/mods \
    --sequences $(cat configs/mods_vlm_subset.txt) --out-json results/qwen3vl8b_lora2.json
```

## Tự kiểm tra không cần GPU

Dùng mô hình Qwen3-VL tí hon khởi tạo ngẫu nhiên cùng bộ tách từ thật để kiểm tra tách token, kích thước lưới token
ảnh, vị trí gắn LoRA, gradient và sinh câu trả lời (CPU, khoảng 1 phút):

```bash
pip install torch transformers peft accelerate opencv-python-headless pyyaml
# chỉ cần các file cấu hình + tokenizer của Qwen/Qwen3-VL-8B-Instruct (~15 MB), không cần trọng số
python tools/vlm_seg.py selftest --processor <thư mục chứa config.json, tokenizer.json, ...>
```

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `tools/vlm_seg.py` | huấn luyện QLoRA, dự đoán, tự kiểm tra |
| `tools/kaggle_run.py` | điều phối trên Kaggle (cài thư viện, tìm dữ liệu, huấn luyện, dự đoán 2 GPU) |
| `tools/eval_mods.py` | chấm bằng toolkit MODS chính thức (clone + vá `third_party/mods_evaluation.patch`) |
| `configs/run.yaml` | cấu hình chạy |
| `configs/mastr1325/` | danh sách ảnh train/val MaSTr1325 |
| `configs/mods_vlm_subset.txt` | 12 sequence MODS dùng để đánh giá |

## Giới hạn cần ghi rõ khi so sánh

- Lưới 24 × 32 ô: mỗi ô khoảng 40 × 40 px ở ảnh MODS gốc 1278 × 958, nên vật nhỏ hơn một ô bị mất.
- 3 epoch LoRA so với 100 epoch của mạng chuyên dụng (thường đủ cho LoRA trên mô hình đã huấn luyện trước, nhưng khác
  giao thức).
- Thời gian đo trên GPU T4, không phải thiết bị nhúng.

## Dữ liệu và trích dẫn

MaSTr1325 (Bovcon và cs., IROS 2019), MODS (Bovcon và cs., IEEE T-ITS 2022), Qwen3-VL (Qwen Team, 2025). Repo không chứa
dữ liệu hay trọng số; tải theo trang của từng bộ dữ liệu và mô hình.
