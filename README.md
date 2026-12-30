# WaRS-VLM

Phân đoạn ảnh mặt nước thành ba lớp (vật cản, nước, trời) bằng một mô hình thị giác–ngôn ngữ (VLM) cỡ lớn, Qwen3-VL-8B,
tinh chỉnh bằng QLoRA. Đây là phần làm thêm cho đồ án môn học, tách khỏi dự án chính
[WaRS](https://github.com/huyhau0504-cmd/WaRS) (eWaSR-Lite trên Raspberry Pi 5 + Hailo-8L).

Câu hỏi: nếu bắt VLM đưa ra **cùng loại đầu ra** với mạng phân đoạn chuyên dụng (mask 3 lớp) và **huấn luyện trên
cùng dữ liệu** (MaSTr1325), thì độ chính xác và tốc độ trên benchmark MODS so với eWaSR-Lite ra sao?

## Cách làm

- **Mô hình:** `Qwen/Qwen3-VL-8B-Instruct` (ViT SigLIP-2 khoảng 0,4 tỉ tham số + mô hình ngôn ngữ Qwen3-8B, 36 lớp),
  nạp 4-bit NF4 để vừa một GPU T4.
- **Đầu ra dạng chữ:** mô hình sinh lưới nhãn 24 × 32 ô, mỗi hàng một dòng, ghi theo đoạn liên tiếp
  `<lớp> <số ô>` từ trái sang phải, vd `sky 12, obstacle 3, water 17` (lớp: obstacle, water, sky). Trên MaSTr1325
  câu trả lời dài trung vị 156 token (tối đa 352). Lưới được phóng lên kích thước ảnh (nearest) thành mask.
- **Vì sao không ghi từng ô:** bản đầu ghi mỗi ô một chữ số (792 token/ảnh). Khoảng 95% chữ số trùng chữ số đứng trước,
  nên mô hình học lối tắt "chép chữ số trước": loss khi huấn luyện thấp nhưng khi tự sinh thì ra toàn một lớp (trời) trên
  mọi ảnh val. Ghi theo đoạn làm mỗi token đều mang thông tin, và dùng tên lớp bằng chữ mà mô hình đã biết nghĩa.
- **Ảnh vào:** 384 × 512 (bội số 32 → 12 × 16 token ảnh sau khi ViT gộp 2 × 2 patch 16 px).
- **QLoRA:** LoRA rank 16 chỉ ở **4 lớp cuối** của mô hình ngôn ngữ (attention + MLP). ViT, bộ gộp và 32 lớp còn lại
  đóng băng. Với 2 lớp cuối, mô hình không học được cách gắn câu trả lời với ảnh.
- **Huấn luyện:** MaSTr1325 (1299 ảnh train, 26 ảnh val, cùng danh sách với WaRS), nhãn lưới = lớp chiếm đa số trong ô,
  lật ngang ngẫu nhiên, loss chỉ trên phần câu trả lời, dòng khác dòng phía trên (chỗ đổi lớp theo chiều dọc) có trọng
  số loss ×3, AdamW lr 5·10⁻⁵ (warmup 50 bước, cosine), 3 epoch, chọn checkpoint theo mIoU trên lưới
  của tập val.
- **Đánh giá:** tập con MODS 12 sequence (1161 khung, `configs/mods_vlm_subset.txt`) bằng toolkit MODS chính thức
  (`tools/eval_mods.py`), cùng giao thức với bảng so sánh VLM trong WaRS. Đo cả thời gian một ảnh đơn lẻ và theo lô.

## Kết quả (kết quả âm)

Báo cáo đầy đủ: [docs/Bao_cao_WaRS-VLM.pdf](docs/Bao_cao_WaRS-VLM.pdf) (nguồn Typst `docs/bao_cao.typ`).

| Lần chạy | Cách ghi | LoRA | mIoU lưới val | F1 MODS | F1 vùng nguy hiểm | Thời gian / ảnh (T4, lô 1) |
|---|---|---|---|---|---|---|
| V4 | chữ số | 2 lớp, lr 2e-4 | phân kỳ | | | |
| V5 (`3b03cce`) | chữ số | 2 lớp | 16,8 % (toàn trời) | | | ≈ 73 s |
| V6 (`4aa1c20`) | theo đoạn | 4 lớp | 28,2 % | 2,4 % | 3,7 % | 19,5 s |
| V7 (`f9eaad9`) | theo đoạn | 36 lớp + bộ gộp | hết bộ nhớ GPU | | | |
| eWaSR-Lite INT8 (Pi 5 + Hailo-8L) | mask | | | 92,9 % | 87,5 % | 0,044 s |

V6 sinh 67 câu trả lời khác nhau cho 1161 khung MODS: đầu ra gần như không phụ thuộc vào ảnh. Với LoRA ở 2 hoặc 4 lớp cuối,
V4–V6 chưa đủ để kết luận VLM không phân đoạn được: so với Text4Seg, các lần chạy này tinh chỉnh quá ít lớp, huấn luyện
quá ít, và nén cả ViT xuống 4-bit. V7 (LoRA 36 lớp + bộ gộp) hết bộ nhớ GPU. V8 (`configs/run.yaml`) theo cấu hình của
Text4Seg: LoRA mọi lớp + bộ gộp, r 64, α 128, lr 2e-4, ViT FP16, lưới 12 × 16, gradient checkpointing, tối đa 8 epoch.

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
mkdir -p preds && ln -s "$PWD/<output Kaggle>/runs/qwen3vl8b_lora4_runs/masks" preds/qwen3vl8b_lora4_runs
python tools/eval_mods.py --pred preds/qwen3vl8b_lora4_runs --mods-root ~/datasets/mods \
    --sequences $(cat configs/mods_vlm_subset.txt) --out-json results/qwen3vl8b_lora4_runs.json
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

- Lưới 24 × 32 ô (V4–V7): mỗi ô khoảng 40 × 40 px ở ảnh MODS gốc 1278 × 958; lưới 12 × 16 (V8): khoảng 80 × 80 px. Vật
  nhỏ hơn một ô bị mất.
- Lượng huấn luyện rất nhỏ: V6 chỉ có 1299 ảnh × 3 epoch, khoảng 3,9 nghìn lượt mẫu. Text4Seg (Lan và cs., ICLR 2025),
  công trình cũng cho VLM sinh mask dạng chữ, dùng 800 nghìn mẫu × 5 epoch, LoRA r 64 ở mọi lớp. V8 làm theo cấu hình
  LoRA của Text4Seg nhưng vẫn chỉ có MaSTr1325.
- Thời gian đo trên GPU T4, không phải thiết bị nhúng.

## Dữ liệu và trích dẫn

MaSTr1325 (Bovcon và cs., IROS 2019), MODS (Bovcon và cs., IEEE T-ITS 2022), Qwen3-VL (Qwen Team, 2025). Repo không chứa
dữ liệu hay trọng số; tải theo trang của từng bộ dữ liệu và mô hình.
