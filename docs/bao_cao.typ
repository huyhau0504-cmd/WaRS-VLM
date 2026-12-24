// Báo cáo đồ án môn học: phân đoạn mặt nước bằng Qwen3-VL-8B tinh chỉnh QLoRA (kết quả âm).
// Dựng PDF: python -c "import typst; typst.compile('docs/bao_cao.typ', output='docs/Bao_cao_WaRS-VLM.pdf', root='.')"
#set document(title: "Phân đoạn mặt nước bằng Qwen3-VL-8B tinh chỉnh QLoRA")
#set page(paper: "a4", margin: (x: 2.2cm, top: 2.3cm, bottom: 2.2cm), numbering: "1",
  header: context { if counter(page).get().first() > 1 [
    #set text(8.5pt, fill: luma(110))
    Đồ án môn học · WaRS-VLM #h(1fr) Qwen3-VL-8B + QLoRA trên MaSTr1325, đánh giá trên MODS
    #v(-4pt) #line(length: 100%, stroke: 0.4pt + luma(190)) ] })
#set text(font: ("Liberation Serif", "DejaVu Serif"), size: 11pt, lang: "vi")
#set par(justify: true, leading: 0.66em, spacing: 0.9em)
#set heading(numbering: "1.1.")
#show heading: set text(font: ("Noto Sans", "DejaVu Sans"), fill: rgb("#0b4f6c"))
#show heading.where(level: 1): set text(15pt)
#show heading.where(level: 2): set text(12.5pt)
#show raw.where(block: true): it => block(fill: rgb("#f4f2ee"), inset: 8pt, radius: 4pt, width: 100%, text(8.4pt, it))
#show raw.where(block: false): it => box(fill: rgb("#f1efe9"), inset: (x: 2pt), outset: (y: 2pt), radius: 2pt, text(9.2pt, it))
#show figure.caption: set text(9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: 0.5pt + luma(170), inset: 5pt)
#show table: set text(9.5pt)
#show table.cell.where(y: 0): set text(weight: "bold")
#let hl(c) = table.cell(fill: rgb("#fdf3c7"), c)

#align(center)[
  #text(18pt, weight: "bold", font: "Noto Sans", fill: rgb("#0b4f6c"))[Phân đoạn mặt nước bằng Qwen3-VL-8B\ tinh chỉnh QLoRA ở các lớp cuối]
  #v(2pt)
  #text(11pt, fill: luma(80))[Báo cáo đồ án môn học · kết quả âm và phân tích nguyên nhân]
]
#v(6pt)

#block(fill: rgb("#f4f8fb"), inset: 10pt, radius: 4pt, width: 100%)[
  *Tóm tắt.* Đồ án kiểm tra một mô hình thị giác–ngôn ngữ (VLM) cỡ 8 tỉ tham số có học được phân đoạn ba lớp (vật cản,
  nước, trời) hay không khi chỉ tinh chỉnh vài lớp cuối của phần ngôn ngữ. Mô hình là Qwen3-VL-8B-Instruct, nạp 4-bit,
  tinh chỉnh LoRA trên 1299 ảnh MaSTr1325. Đầu ra là lưới nhãn 24 × 32 ô viết dưới dạng chữ. Mạng phân đoạn chuyên dụng
  eWaSR-Lite được huấn luyện trên cùng dữ liệu này. Sau ba lần chạy trên Kaggle (GPU T4), lần tốt nhất đạt mIoU 28,2 %
  trên lưới của tập val. Trên tập con 12 sequence của benchmark MODS, F1 phát hiện vật cản là 2,4 % và sai số mép nước là
  544 px. eWaSR-Lite INT8 trên Raspberry Pi 5 + Hailo-8L đạt F1 92,9 % ở cùng giao thức. Mô hình sinh 67 câu trả lời khác
  nhau cho 1161 khung, nên đầu ra gần như không phụ thuộc vào ảnh. Kết luận: với cấu hình LoRA 2 hoặc 4 lớp cuối, Qwen3-VL-8B
  không học được phân đoạn mặt nước từ MaSTr1325.
]

= Mục tiêu

Dự án chính WaRS dùng eWaSR-Lite, một mạng phân đoạn 3 lớp chạy 0,044 s/khung trên Raspberry Pi 5 + Hailo-8L. Ở báo
cáo trước, ba VLM dùng nguyên bản (OWLv2, PaliGemma 2, Qwen2.5-VL) được cho phát hiện vật cản bằng hộp bao, và cả ba đều
có F1 vùng nguy hiểm thấp hơn eWaSR-Lite. So sánh đó chưa công bằng ở hai điểm: VLM không được huấn luyện trên dữ liệu
mặt nước, và đầu ra là hộp bao chứ không phải mask.

Đồ án này bỏ hai điểm chênh đó. Câu hỏi đặt ra: nếu VLM được tinh chỉnh trên cùng MaSTr1325 và phải đưa ra cùng loại đầu
ra (mask vật cản / nước / trời), độ chính xác và tốc độ trên MODS so với eWaSR-Lite là bao nhiêu? Yêu cầu của đề bài là
chỉ tinh chỉnh 1–2 lớp cuối, để giữ nguyên phần lớn kiến thức đã học trước của mô hình.

= Phương pháp

== Mô hình

Qwen3-VL-8B-Instruct gồm ba phần:
+ Bộ mã hóa ảnh ViT SigLIP-2 (27 khối, patch 16 px).
+ Bộ gộp (merger): gộp 2 × 2 patch thành một token ảnh. Ảnh vào 384 × 512 thành 12 × 16 = 192 token ảnh.
+ Mô hình ngôn ngữ Qwen3-8B (36 lớp Transformer): sinh câu trả lời từng token một.

Mô hình được nạp 4-bit NF4 (bitsandbytes), tính toán ở FP16, để vừa một GPU T4 16 GB. Tham số LoRA giữ ở FP32.

== Đầu ra dạng chữ

Mask được thu nhỏ thành lưới 24 × 32 ô. Mỗi ô lấy lớp chiếm nhiều pixel nhất. Pixel không xác định (mã 4 của MaSTr1325)
không được tính khi bỏ phiếu. Mỗi hàng của lưới là một dòng chữ. Lưới đọc ra được phóng lên kích thước ảnh gốc
(nội suy gần nhất) rồi tô màu theo quy ước của MODS. Hai cách ghi hàng đã được thử:

#figure(
  table(columns: (auto, 1fr, auto),
    [Cách ghi], [Ví dụ một hàng], [Số token / ảnh],
    [Từng ô một chữ số (V4, V5)], [`22222222222200011111111111111111`], [792],
    [Theo đoạn liên tiếp (V6)], [`sky 12, obstacle 3, water 17`], [156 (trung vị), tối đa 352],
  ),
  caption: [Hai cách ghi lưới nhãn thành chữ. Số token đo bằng bộ tách từ của Qwen trên nhãn MaSTr1325 (1 ảnh trong mỗi 5 ảnh train).],
)

Câu lệnh (prompt) mô tả lưới 24 × 32 và quy ước lớp, giống nhau cho mọi ảnh. Bộ đọc câu trả lời chịu được lỗi định dạng.
Dòng thiếu ô được kéo dài bằng lớp cuối, dòng thừa ô bị cắt. Câu trả lời thiếu dòng thì dòng cuối được lặp lại.

== LoRA

LoRA rank 16, hệ số α = r, dropout 0,05, gắn vào 7 ma trận chiếu của mỗi lớp được chọn: q, k, v, o của attention và gate,
up, down của MLP. ViT, bộ gộp và các lớp ngôn ngữ còn lại đóng băng. Với 2 lớp cuối có khoảng 2,4 triệu tham số học được.
Với 4 lớp cuối có 4 849 664 tham số, bằng 0,055 % tổng số 8,77 tỉ.

== Huấn luyện và đánh giá

Dữ liệu huấn luyện là MaSTr1325, chia 1299 ảnh train và 26 ảnh val như dự án WaRS. Augmentation duy nhất là lật ngang
ngẫu nhiên, áp cho cả ảnh và nhãn. Loss là cross-entropy trên các token câu trả lời, phần câu lệnh không tính. Ở V6, các
dòng khác dòng phía trên (nơi lớp đổi theo chiều dọc) và dòng đầu có trọng số loss 3, các dòng khác trọng số 1.

Bộ tối ưu là AdamW, tích lũy gradient 8 ảnh, cắt chuẩn gradient ở 1,0, warmup 50 bước rồi giảm theo cosine. Mỗi lần chạy
gồm 3 epoch. Hết mỗi epoch, mô hình tự sinh câu trả lời cho 26 ảnh val, và mIoU trên lưới được dùng để chọn checkpoint.
Adapter tốt nhất được dùng để dự đoán 1161 khung của 12 sequence MODS. Kết quả chấm bằng toolkit MODS chính thức, cùng
giao thức với bảng VLM của dự án WaRS.

= Các lần chạy

#figure(
  table(columns: (auto, 1.4fr, 1.6fr, 1.6fr),
    [], [V4], [V5], [V6],
    [Cách ghi], [chữ số], [chữ số], [theo đoạn, trọng số 3 ở dòng đổi lớp],
    [Lớp có LoRA], [2 lớp cuối, α = 2r], [2 lớp cuối, α = r], [4 lớp cuối, α = r],
    [Tốc độ học], [2 · 10#super[−4]], [5 · 10#super[−5]], [5 · 10#super[−5]],
    [Diễn biến loss], [phân kỳ, dừng giữa chừng], [tăng từ 0,05 lên 0,39], [giảm từ 1,00 xuống 0,39 rồi đứng yên],
    [mIoU lưới val tốt nhất], [không có], [16,8 %], [28,2 % (epoch 2 / 3)],
    [Tỉ lệ ô đoán vật cản / nước / trời], [không có], [0 / 0 / 100 %], [4,6 / 9,5 / 85,9 %],
    [Thời gian sinh 1 ảnh (T4)], [không có], [≈ 73 s], [19,5 s],
  ),
  caption: [Ba lần chạy trên Kaggle (notebook `vlmwas`). Thời gian đo ở lô 1, trung vị 10 khung đầu.],
)

V4 dùng tốc độ học 2 · 10#super[−4], theo cấu hình QLoRA hay gặp cho mô hình ngôn ngữ. Ở FP16 trên T4, loss tăng vọt và
không có adapter dùng được.

V5 giảm tốc độ học xuống 4 lần và thêm cơ chế bỏ qua ảnh có loss bất thường. Huấn luyện ổn định, không ảnh nào bị bỏ qua.
Tuy vậy, mô hình sinh toàn chữ số 2 (trời) cho mọi ảnh val ở cả 3 epoch. Nguyên nhân nằm ở cách ghi: trong nhãn MaSTr1325
khoảng 95 % chữ số trùng với chữ số đứng ngay trước. Khi huấn luyện, mô hình luôn được cho xem chữ số đúng phía trước
(teacher forcing), nên đoán "chép chữ số trước" đã cho loss thấp mà không cần nhìn ảnh. Khi tự sinh, chữ số đầu tiên là 2
(hàng trên cùng thường là trời) và lối tắt này lặp lại số 2 đến hết.

V6 sửa cả hai phía. Cách ghi theo đoạn làm mỗi token mang thông tin (tên lớp hoặc độ dài đoạn), và tên lớp bằng chữ là từ
mô hình đã biết nghĩa. Số lớp có LoRA tăng từ 2 lên 4. Mô hình hết sụp về một lớp và mIoU lưới tăng từ 16,8 % lên 28,2 %.
Mức này vẫn thấp: đoán mọi ô là trời đã cho mIoU 16,8 % (V5), và V6 chỉ cao hơn mức đó 11,4 điểm.

= Kết quả trên MODS

#figure(
  table(columns: (1.8fr, auto, auto, 1.4fr),
    [Phương pháp], [F1 (%)], [F1 vùng nguy hiểm (%)], [Thời gian / khung],
    hl[eWaSR-Lite INT8 (Pi 5 + Hailo-8L)], hl[92,9], hl[87,5], hl[0,044 s],
    [OWLv2, ngưỡng 0,2 (nguyên bản, hộp bao)], [92,0], [59,6], [0,59 s (T4)],
    [PaliGemma 2 3B (nguyên bản, hộp bao)], [74,6], [67,3], [3,0 s (T4)],
    [Qwen2.5-VL 3B (nguyên bản, hộp bao)], [71,2], [49,6], [12,9 s (T4)],
    [Qwen3-VL-8B + LoRA 4 lớp cuối (V6, mask)], [2,4], [3,7], [4,5 s (lô 8), 19,5 s (lô 1), T4],
  ),
  caption: [Tập con MODS 12 sequence, 1161 khung, toolkit MODS chính thức. Các dòng OWLv2, PaliGemma 2 và Qwen2.5-VL
    lấy từ báo cáo VLM trước. Ở các dòng này hộp bao được tô thành mask vật cản trước khi chấm.],
)

Chi tiết của V6 theo toolkit MODS:
- Vật cản: 90 phát hiện đúng, 817 báo động sai, 6494 bỏ sót. Precision 9,9 %, recall 1,4 %.
- Vùng nguy hiểm (vật trong 15 m): 23 đúng, 813 sai, 401 sót.
- Mép nước: RMSE 544 px, 99,3 % sai số là vượt lên phía trên mép thật. Tỉ lệ phát hiện ranh giới nước–bờ 0,02 %.

Ba dấu hiệu cho thấy đầu ra của V6 gần như không phụ thuộc vào ảnh:
+ 1161 khung chỉ cho 67 câu trả lời khác nhau. Các câu đều theo một khuôn: trời ở các dòng trên, vài ô vật cản, nước ở dưới.
+ Chỉ 311 / 1161 câu trả lời có đúng 24 dòng. Số dòng dao động từ 22 đến 40. Trong khi đó 99 % số dòng có tổng đúng 32 ô.
  Mô hình học được cách viết một dòng nhưng không đếm được số dòng.
+ Trên 26 ảnh val, 85,9 % số ô bị đoán là trời. Hình 1 cho thấy mặt nước cũng bị gán là trời.

#figure(
  image("img/mods_v6.jpg", width: 100%),
  caption: [Khung giữa của ba sequence MODS (không chọn tay). Cột trái: ảnh gốc. Cột giữa: eWaSR-Lite INT8. Cột phải:
    Qwen3-VL-8B + LoRA (V6). Màu vàng là vật cản, xanh đậm là nước, xanh nhạt là trời.],
)

= Phân tích

Dữ liệu ở trên cho phép kết luận chắc về những điểm sau:
- Cách ghi lưới bằng chữ số gây lối tắt "chép chữ số trước". Đổi sang ghi theo đoạn đã bỏ được hiện tượng sụp về một lớp
  (V5 so với V6).
- Với LoRA ở 2 hoặc 4 lớp cuối, 3 epoch trên 1299 ảnh, mô hình học được định dạng câu trả lời. Dấu hiệu là 99 % dòng có
  tổng đúng 32 ô. Nhưng mô hình không học được nội dung câu trả lời theo ảnh: loss dừng ở 0,39, mIoU val 28 %, và chỉ có
  67 câu trả lời khác nhau.

Những điểm chưa tách được, vì chưa có thí nghiệm tương ứng:
- Chưa chạy LoRA trên toàn bộ 36 lớp ngôn ngữ và bộ gộp. Vì vậy chưa biết thất bại là do số lớp được tinh chỉnh quá ít,
  hay do cách bắt VLM sinh mask dạng chữ.
- Chưa chạy quá 3 epoch. eWaSR-Lite cần khoảng 29–42 epoch để đạt 99 % mIoU val (log của dự án WaRS). Tuy vậy, loss
  của V6 không giảm nữa từ giữa epoch 1, nên chỉ tăng số epoch ở cùng cấu hình khó thay đổi kết quả.

Về chi phí: dù kết quả chính xác hơn, cách tiếp cận này vẫn chậm hơn eWaSR-Lite khoảng 440 lần ở chế độ một ảnh. So sánh
này là 19,5 s trên GPU T4 với 0,044 s trên Raspberry Pi 5 + Hailo-8L. Lý do là mỗi ảnh cần sinh khoảng 150–350 token, mỗi
token là một lượt chạy toàn bộ 36 lớp của mô hình 8 tỉ tham số. Mô hình 8 tỉ tham số cũng không chạy được trên Hailo-8L.

= Giới hạn của thí nghiệm

- Lưới 24 × 32: mỗi ô khoảng 40 × 40 px ở ảnh MODS 1278 × 958, nên vật nhỏ hơn một ô bị mất dù mô hình đoán đúng. Giới
  hạn này chỉ giải thích một phần F1 thấp, vì cả mép nước (vật lớn) cũng sai 544 px.
- Mỗi cấu hình chỉ chạy một lần (seed 0). mIoU val tính trên 26 ảnh.
- Thời gian đo trên GPU T4 của Kaggle, không phải thiết bị nhúng.
- Các VLM ở báo cáo trước dùng nguyên bản và trả hộp bao, nên không cùng điều kiện với V6.

= Kết luận

Qwen3-VL-8B tinh chỉnh QLoRA ở 2 hoặc 4 lớp cuối không học được phân đoạn vật cản / nước / trời từ MaSTr1325. Lần chạy tốt
nhất (V6) đạt mIoU lưới val 28,2 % và F1 2,4 % trên tập con MODS. eWaSR-Lite INT8 trên Raspberry Pi 5 + Hailo-8L đạt
F1 92,9 % và nhanh hơn khoảng 440 lần. Thí nghiệm cũng cho thấy cách mã hóa mask thành chữ ảnh hưởng trực tiếp tới việc
huấn luyện. Ghi từng ô một ký tự tạo lối tắt chép ký tự trước và làm mô hình sụp về một lớp. Ghi theo đoạn bỏ được lối
tắt này. Với bài toán an toàn thời gian thực trên thuyền, mạng phân đoạn chuyên dụng vẫn là lựa chọn phù hợp. Hướng tiếp
theo nếu cần là LoRA trên toàn bộ lớp ngôn ngữ, để tách ảnh hưởng của số lớp tinh chỉnh khỏi ảnh hưởng của đầu ra dạng chữ.

= Chạy lại

Mã nguồn: `github.com/huyhau0504-cmd/WaRS-VLM`. Commit của từng lần chạy: V5 `3b03cce`, V6 `4aa1c20`.

```bash
# Kaggle: notebook từ notebooks/kaggle_vlmseg.ipynb, Add Input mastr1325 + mods-vlm-subset, GPU T4 x2, Internet On
# cấu hình V6 ở configs/run.yaml, sau đó Save Version → Save & Run All

# chấm trên máy (toolkit MODS trong venv riêng)
python tools/eval_mods.py --pred preds/qwen3vl8b_lora4_runs --mods-root ~/datasets/mods \
    --sequences $(cat configs/mods_vlm_subset.txt) --out-json results/qwen3vl8b_lora4_runs.json

# tự kiểm tra trên CPU với mô hình tí hon (chỉ cần file cấu hình + tokenizer của Qwen3-VL-8B-Instruct)
python tools/vlm_seg.py selftest --processor <thư mục cấu hình>
```

Output V6 gồm `train_log.csv`, `adapter_best/`, `masks/<seq>/<khung>.png`, `raw_*.jsonl` (câu trả lời thô) và
`timing_*.json`.
