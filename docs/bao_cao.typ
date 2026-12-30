// Báo cáo đồ án môn học: phân đoạn mặt nước bằng Qwen3-VL-8B tinh chỉnh QLoRA (cấu trúc, các lần chạy, kết quả).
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

#let bx(fill, body) = box(fill: fill, inset: 6pt, radius: 3pt, stroke: 0.4pt + luma(150), text(8.6pt, body))
#let FZ = rgb("#ecebe8")   // khối đóng băng
#let LR = rgb("#fde3c8")   // khối có LoRA
#let IO = rgb("#e7f1fb")   // dữ liệu vào/ra
#align(center)[
  #text(18pt, weight: "bold", font: "Noto Sans", fill: rgb("#0b4f6c"))[Phân đoạn mặt nước bằng Qwen3-VL-8B\ tinh chỉnh QLoRA]
  #v(2pt)
  #text(11pt, fill: luma(80))[Báo cáo đồ án môn học · cấu trúc, các lần chạy, kết quả]
]
#v(6pt)

#block(fill: rgb("#f4f8fb"), inset: 10pt, radius: 4pt, width: 100%)[
  *Tóm tắt.* Đồ án kiểm tra một mô hình thị giác–ngôn ngữ (VLM) cỡ 8 tỉ tham số có học được phân đoạn ba lớp (vật cản,
  nước, trời) khi tinh chỉnh LoRA trên MaSTr1325 hay không. MaSTr1325 cũng là dữ liệu huấn luyện của mạng phân đoạn
  eWaSR-Lite trong dự án WaRS. Mô hình là Qwen3-VL-8B-Instruct, nạp 4-bit để vừa GPU T4. Đầu ra là lưới nhãn 24 × 32 ô do mô
  hình viết thành chữ, sau đó được đổi lại thành mask. Đã chạy 4 lần trên Kaggle (V4–V7). Lần tốt nhất có kết quả (V6,
  LoRA 4 lớp cuối) đạt mIoU 28,2 % trên lưới của tập val. Trên tập con 12 sequence của benchmark MODS, F1 phát hiện vật
  cản của V6 là 2,4 %, so với 92,9 % của eWaSR-Lite INT8 trên Raspberry Pi 5 + Hailo-8L. V7 gắn LoRA vào cả 36 lớp ngôn
  ngữ và bộ gộp token ảnh, nhưng hết bộ nhớ GPU ở bước lan truyền ngược đầu tiên. So với Text4Seg @text4seg, công trình
  cũng cho VLM sinh mask dạng chữ, các lần chạy V4–V6 tinh chỉnh quá ít lớp, huấn luyện quá ít và nén cả ViT xuống 4-bit.
  Vì vậy kết quả hiện tại chưa đủ để kết luận VLM không phân đoạn được. V8 chạy theo cấu hình LoRA của Text4Seg.
]

= Mục tiêu

Dự án chính WaRS dùng eWaSR-Lite, một mạng phân đoạn 3 lớp chạy 0,044 s/khung trên Raspberry Pi 5 + Hailo-8L. Ở báo
cáo trước, ba VLM dùng nguyên bản (OWLv2, PaliGemma 2, Qwen2.5-VL) được cho phát hiện vật cản bằng hộp bao. Cả ba có F1
vùng nguy hiểm thấp hơn eWaSR-Lite. So sánh đó chưa công bằng ở hai điểm: VLM không được huấn luyện trên dữ liệu mặt
nước, và đầu ra là hộp bao chứ không phải mask.

Đồ án này bỏ hai điểm chênh đó. Câu hỏi: nếu VLM được tinh chỉnh trên cùng MaSTr1325 và phải đưa ra cùng loại đầu ra
(mask vật cản / nước / trời), độ chính xác và tốc độ trên MODS so với eWaSR-Lite là bao nhiêu? Đề bài yêu cầu chỉ tinh
chỉnh 1–2 lớp cuối để giữ phần lớn kiến thức đã học trước của mô hình. Khi cấu hình này không học được, số lớp tinh chỉnh
được tăng dần (2, 4, rồi toàn bộ 36 lớp) để tìm nguyên nhân.

= Cấu trúc

== Kiến trúc Qwen3-VL-8B và vị trí gắn LoRA

#figure(
  grid(columns: 9, gutter: 4pt, align: center + horizon,
    bx(IO)[Ảnh RGB\ 384 × 512], sym.arrow.r,
    bx(FZ)[ViT SigLIP-2\ 27 khối, patch 16\ → 24 × 32 patch], sym.arrow.r,
    bx(LR)[Bộ gộp (merger)\ 2 × 2 patch → 1 token\ → 192 token ảnh], sym.arrow.r,
    bx(LR)[Qwen3-8B\ 36 lớp Transformer\ + câu lệnh], sym.arrow.r,
    bx(IO)[Chữ:\ "sky 12,\ water 20"]),
  caption: [Đường đi của một ảnh qua Qwen3-VL-8B. Xám: đóng băng ở mọi lần chạy. Cam: nơi có thể gắn LoRA. V5 gắn vào 2
    lớp cuối của Qwen3-8B, V6 vào 4 lớp cuối, V7 vào cả 36 lớp và bộ gộp.],
)

#figure(
  table(columns: (auto, 1fr, auto), align: (left, left, center),
    [Thành phần], [Cấu hình], [Ở đồ án],
    [ViT SigLIP-2], [27 khối, chiều ẩn 1152, 16 đầu attention, patch 16 × 16 px], [đóng băng],
    [Bộ gộp (merger)], [gộp 2 × 2 patch, 2 lớp Linear, chiếu lên chiều 4096. Thêm 3 bộ gộp deepstack lấy đặc trưng ở khối
      8, 16, 24 của ViT và cộng vào 3 lớp đầu của Qwen3-8B], [LoRA ở V7],
    [Qwen3-8B], [36 lớp, chiều ẩn 4096, MLP 12 288, 32 đầu query / 8 đầu key-value, từ vựng 151 936], [LoRA ở 2 / 4 / 36 lớp],
    [Lượng tử hóa], [trọng số 4-bit NF4 (bitsandbytes), tính toán FP16, tham số LoRA FP32], [],
  ),
  caption: [Các thành phần của Qwen3-VL-8B-Instruct (theo `config.json` của mô hình).],
)

LoRA thêm vào mỗi ma trận W đóng băng một tích B·A có hạng r = 16. Chỉ A và B được học. Trong một lớp Qwen3-8B, LoRA gắn
vào 7 ma trận: q, k, v, o của attention và gate, up, down của MLP. Hệ số α = r, dropout 0,05.

#figure(
  table(columns: (auto, 1fr, auto, auto),
    [Lần chạy], [Vị trí LoRA], [Tham số học được], [Tỉ lệ],
    [V4, V5], [2 lớp cuối của Qwen3-8B], [≈ 2,4 triệu], [≈ 0,03 %],
    [V6], [4 lớp cuối của Qwen3-8B], [4 849 664], [0,055 %],
    [V7], [36 lớp của Qwen3-8B + 4 bộ gộp], [44 793 856], [0,51 %],
  ),
  caption: [Số tham số LoRA (in ra bởi PEFT lúc huấn luyện, tổng tham số 8,77–8,81 tỉ).],
)

== Đầu ra dạng chữ

VLM chỉ sinh được chữ, nên mask được đổi thành chữ và ngược lại. Mask được thu nhỏ thành lưới 24 × 32 ô, mỗi ô lấy lớp
chiếm nhiều pixel nhất. Pixel không xác định (mã 4 của MaSTr1325) không được tính khi bỏ phiếu. Mỗi hàng của lưới là một
dòng chữ. Khi dự đoán, lưới đọc ra được phóng lên kích thước ảnh gốc (nội suy gần nhất) rồi tô màu theo quy ước của MODS.

#figure(
  table(columns: (auto, 1fr, auto),
    [Cách ghi], [Ví dụ một hàng], [Số token / ảnh],
    [Từng ô một chữ số (V4, V5)], [`22222222222200011111111111111111`], [792],
    [Theo đoạn liên tiếp (V6, V7)], [`sky 12, obstacle 3, water 17`], [156 (trung vị), tối đa 352],
  ),
  caption: [Hai cách ghi lưới nhãn thành chữ. Số token đo bằng bộ tách từ của Qwen trên nhãn MaSTr1325 (1 ảnh trong mỗi 5 ảnh train).],
)

Câu lệnh (prompt) mô tả lưới 24 × 32 và quy ước lớp, giống nhau cho mọi ảnh. Bộ đọc câu trả lời chịu được lỗi định dạng:
dòng thiếu ô được kéo dài bằng lớp cuối, dòng thừa ô bị cắt, câu trả lời thiếu dòng thì dòng cuối được lặp lại.

== Một mẫu huấn luyện

+ Đọc ảnh và mask MaSTr1325, co về 384 × 512. Lật ngang ngẫu nhiên cả hai (augmentation duy nhất).
+ Mask → lưới 24 × 32 → câu trả lời dạng chữ.
+ Ghép câu lệnh, ảnh và câu trả lời theo mẫu hội thoại của Qwen, rồi tách token. Mỗi token câu trả lời có một trọng số:
  dòng khác dòng phía trên (nơi lớp đổi theo chiều dọc) và dòng đầu có trọng số 3, các dòng khác trọng số 1 (từ V6).
+ Chạy mô hình một lượt. Chỉ tính logit ở vị trí câu trả lời, vì từ vựng có 151 936 token và tính logit cho cả chuỗi
  tốn nhiều bộ nhớ.
+ Loss là cross-entropy có trọng số trên các token câu trả lời. Phần câu lệnh không tính loss.
+ Tích lũy gradient 8 ảnh, cắt chuẩn gradient ở 1,0, cập nhật bằng AdamW. Tốc độ học warmup 50 bước rồi giảm theo cosine.
  Ảnh có loss không hữu hạn hoặc lớn hơn 5 lần trung vị 200 ảnh gần nhất bị bỏ qua (chống phân kỳ ở FP16).

Hết mỗi epoch, mô hình tự sinh câu trả lời cho 26 ảnh val. mIoU trên lưới được dùng để chọn adapter tốt nhất. Tỉ lệ ô của
từng lớp được in ra để phát hiện sớm việc mô hình sụp về một lớp.

== Quy trình chạy

#figure(
  grid(columns: 7, gutter: 4pt, align: center + horizon,
    bx(IO)[GitHub\ WaRS-VLM], sym.arrow.r,
    bx(LR)[Kaggle, GPU 0:\ huấn luyện QLoRA\ 3 epoch → adapter_best], sym.arrow.r,
    bx(LR)[Kaggle, 2 GPU T4:\ dự đoán 1161 khung MODS\ (mỗi GPU một nửa)], sym.arrow.r,
    bx(FZ)[Laptop:\ toolkit MODS\ chính thức → F1]),
  caption: [Quy trình một lần chạy. Notebook Kaggle clone repo rồi gọi `tools/kaggle_run.py`; cấu hình ở `configs/run.yaml`.],
)

#figure(
  table(columns: (5.4cm, 1fr), align: left,
    [Đường dẫn], [Nội dung],
    [`tools/vlm_seg.py`], [đổi mask ↔ chữ, nạp mô hình 4-bit, gắn LoRA, huấn luyện, sinh câu trả lời, dự đoán, tự kiểm tra (`selftest`)],
    [`tools/kaggle_run.py`], [cài thư viện, tìm dữ liệu trong Input của Kaggle, huấn luyện trên GPU 0, dự đoán song song 2 GPU, ghi `STATUS.json`],
    [`tools/eval_mods.py`], [chấm bằng toolkit MODS chính thức (clone, rồi vá bằng\ `third_party/mods_evaluation.patch`)],
    [`configs/run.yaml`], [tên lần chạy và tham số huấn luyện / dự đoán],
    [`configs/mastr1325/`,\ `configs/mods_vlm_subset.txt`], [danh sách 1299 ảnh train / 26 ảnh val; 12 sequence MODS dùng để chấm],
    [`notebooks/kaggle_vlmseg.ipynb`], [notebook Kaggle (clone repo, gọi `kaggle_run.py`)],
  ),
  caption: [Mã nguồn (`github.com/huyhau0504-cmd/WaRS-VLM`).],
)

Trước mỗi lần chạy trên Kaggle, `vlm_seg.py selftest` chạy trên CPU với một mô hình Qwen3-VL tí hon khởi tạo ngẫu nhiên và
bộ tách từ thật. Bước này kiểm tra việc đổi mask ↔ chữ, trọng số loss từng token, vị trí gắn LoRA, gradient và việc sinh
câu trả lời. Một kịch bản thứ hai chạy trọn hàm huấn luyện trên 8 ảnh MaSTr1325.

= Những gì đã làm

#figure(
  table(columns: (auto, 1fr), align: (center, left),
    [Bước], [Nội dung],
    [1], [Viết pipeline: đổi mask ↔ chữ, nạp Qwen3-VL-8B 4-bit, gắn LoRA, huấn luyện, dự đoán, chấm bằng toolkit MODS. Tự kiểm tra trên CPU.],
    [2], [V4: lưới chữ số, LoRA 2 lớp cuối, lr 2 · 10#super[−4]. Loss phân kỳ.],
    [3], [Thêm warmup, cơ chế bỏ qua ảnh có loss bất thường, giảm lr. V5: huấn luyện ổn định nhưng mô hình sụp về toàn "trời".],
    [4], [Phân tích nguyên nhân sụp (lối tắt chép chữ số trước). Đổi sang ghi theo đoạn, thêm trọng số loss ở dòng đổi lớp, LoRA 4 lớp cuối.],
    [5], [V6: hết sụp về một lớp, mIoU lưới val 28,2 %. Chấm trên MODS: F1 2,4 %. Phân tích 1161 câu trả lời.],
    [6], [Thêm LoRA cho toàn bộ lớp và bộ gộp token ảnh. V7: hết bộ nhớ GPU ở bước lan truyền ngược đầu tiên.],
    [7], [Thêm gradient checkpointing (`--grad-ckpt`), kiểm tra trên CPU.],
    [8], [So sánh với Text4Seg, tìm ra các chỗ cấu hình sai (mục 6.2). V8: LoRA mọi lớp + bộ gộp, r 64, α 128, lr 2 · 10#super[−4], ViT FP16, lưới 12 × 16, tối đa 8 epoch. Đang chạy.],
  ),
  caption: [Các bước đã làm, theo thứ tự.],
)

= Các lần chạy

#figure(
  table(columns: (auto, 1fr, 1fr, 1.2fr, 1.2fr),
    [], [V4], [V5], [V6], [V7],
    [Cách ghi], [chữ số], [chữ số], [theo đoạn, trọng số 3 ở dòng đổi lớp], [như V6],
    [Lớp có LoRA], [2 lớp cuối, α = 2r], [2 lớp cuối, α = r], [4 lớp cuối, α = r], [36 lớp + bộ gộp, α = r],
    [Tốc độ học], [2 · 10#super[−4]], [5 · 10#super[−5]], [5 · 10#super[−5]], [1 · 10#super[−4]],
    [Diễn biến loss], [phân kỳ], [tăng từ 0,05 lên 0,39], [giảm từ 1,00 xuống 0,39 rồi đứng yên], [hết bộ nhớ GPU ở ảnh đầu],
    [mIoU lưới val tốt nhất], [không có], [16,8 %], [28,2 % (epoch 2 / 3)], [không có],
    [Tỉ lệ ô đoán vật cản / nước / trời], [không có], [0 / 0 / 100 %], [4,6 / 9,5 / 85,9 %], [không có],
    [Thời gian sinh 1 ảnh (T4)], [không có], [≈ 73 s], [19,5 s], [không có],
  ),
  caption: [Các lần chạy trên Kaggle (notebook `vlmwas`). Thời gian đo ở lô 1, trung vị 10 khung đầu.],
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

V7 gắn LoRA vào cả 36 lớp Qwen3-8B và 4 bộ gộp token ảnh (44,8 triệu tham số học được). Lượt lan truyền ngược phải giữ
activation của cả 36 lớp, vượt 14,5 GB của T4. Bản sửa bật gradient checkpointing: mỗi lớp chỉ giữ đầu vào, phần còn lại
được tính lại khi lan truyền ngược. Bản này đã qua kiểm tra trên CPU và chờ chạy lại trên Kaggle.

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

== Mức trần do lưới

VLM chỉ ghi được lưới thô, nên ngay cả khi đoán đúng mọi ô, F1 trên MODS vẫn thấp hơn mask đầy đủ. Để đo phần mất này, mask
của eWaSR-Lite INT8 được thu về lưới theo đúng cách tạo nhãn huấn luyện VLM (lớp đa số trong mỗi ô), phóng lại kích thước
cũ rồi chấm bằng toolkit MODS (`tools/grid_upper_bound.py`).

#figure(
  table(columns: (1.6fr, auto, auto, auto),
    [Mask], [F1 (%)], [F1 vùng nguy hiểm (%)], [RMSE mép nước (px)],
    [eWaSR-Lite INT8, đầy đủ], [92,9], [87,5], [],
    [eWaSR-Lite INT8 thu về lưới 24 × 32 (V4–V7)], [76,6], [67,8], [81],
    [eWaSR-Lite INT8 thu về lưới 12 × 16 (V8)], [70,2], [63,9], [224],
    [V6 (Qwen3-VL-8B, lưới 24 × 32)], [2,4], [3,7], [544],
  ),
  caption: [Mức trần do lưới trên cùng tập con MODS (12 sequence, 1161 khung).],
)

Lưới 24 × 32 làm mất 16,3 điểm F1, lưới 12 × 16 làm mất 22,7 điểm, chủ yếu do bỏ sót vật nhỏ hơn một ô. V6 đạt 2,4 % so với mức
trần 76,6 %, nên thất bại của V6 nằm ở mô hình chứ không ở lưới. Khi so VLM với eWaSR-Lite, cần đọc kết quả VLM so với mức
trần này, bên cạnh so với mask đầy đủ.

Chi tiết của V6 theo toolkit MODS:
- Vật cản: 90 phát hiện đúng, 817 báo động sai, 6494 bỏ sót. Precision 9,9 %, recall 1,4 %.
- Vùng nguy hiểm (vật trong 15 m): 23 đúng, 813 sai, 401 sót.
- Mép nước: RMSE 544 px, 99,3 % sai số là vượt lên phía trên mép thật. Tỉ lệ phát hiện ranh giới nước–bờ 0,02 %.

Ba dấu hiệu cho thấy đầu ra của V6 gần như không phụ thuộc vào ảnh:
+ 1161 khung chỉ cho 67 câu trả lời khác nhau. Các câu đều theo một khuôn: trời ở các dòng trên, vài ô vật cản, nước ở dưới.
+ Chỉ 311 / 1161 câu trả lời có đúng 24 dòng. Số dòng dao động từ 22 đến 40. Trong khi đó 99 % số dòng có tổng đúng 32 ô.
  Mô hình học được cách viết một dòng nhưng không đếm được số dòng.
+ Trên 26 ảnh val, 85,9 % số ô bị đoán là trời. @fig-mods cho thấy mặt nước cũng bị gán là trời.

#figure(
  image("img/mods_v6.jpg", width: 100%),
  caption: [Khung giữa của ba sequence MODS (không chọn tay). Cột trái: ảnh gốc. Cột giữa: eWaSR-Lite INT8. Cột phải:
    Qwen3-VL-8B + LoRA (V6). Màu vàng là vật cản, xanh đậm là nước, xanh nhạt là trời.],
) <fig-mods>

= Phân tích

== Điều kết luận được từ V4–V6

Dữ liệu ở trên cho phép kết luận chắc về những điểm sau:
- Cách ghi lưới bằng chữ số gây lối tắt "chép chữ số trước". Đổi sang ghi theo đoạn đã bỏ được hiện tượng sụp về một lớp
  (V5 so với V6).
- Với LoRA ở 2 hoặc 4 lớp cuối, 3 epoch trên 1299 ảnh, mô hình học được định dạng câu trả lời. Dấu hiệu là 99 % dòng có
  tổng đúng 32 ô. Nhưng mô hình không học được nội dung câu trả lời theo ảnh: loss dừng ở 0,39, mIoU val 28 %, và chỉ có
  67 câu trả lời khác nhau.

== So sánh với Text4Seg: các chỗ cấu hình sai

Text4Seg @text4seg cũng biến mask thành chữ: mỗi ô của lưới 16 × 16 được ghi bằng tên lớp, và mỗi hàng được nén theo đoạn
(R-RLE), gần giống cách ghi của V6. Với cách này, Text4Seg đạt cIoU khoảng 69–71 % trên RefCOCO mà không cần SAM làm mịn
mask. Như vậy VLM sinh mask dạng chữ là khả thi. Bảng dưới so cấu hình của hai bên.

#figure(
  table(columns: (auto, 1fr, 1fr), align: (left, left, left),
    [], [Text4Seg], [Đồ án (V6)],
    [Vị trí LoRA], [mọi lớp Linear của mô hình ngôn ngữ và bộ nối ảnh–chữ], [4 lớp cuối],
    [Rank, tham số học được], [r 64, α 128, khoảng 160 triệu (khoảng 2 %)], [r 16, α 16, 4,8 triệu (0,055 %)],
    [Dữ liệu × epoch], [800 nghìn mẫu × 5 epoch (khoảng 4 triệu lượt)], [1299 ảnh × 3 epoch (khoảng 3,9 nghìn lượt)],
    [Tốc độ học], [2 · 10#super[−4]], [5 · 10#super[−5]],
    [Độ chính xác số], [FP16, ViT không nén], [mô hình ngôn ngữ và cả ViT nén 4-bit],
    [Lưới], [16 × 16], [24 × 32],
  ),
  caption: [Cấu hình của Text4Seg (mục 4.1 và phụ lục A.2 của bài báo) so với V6.],
)

Từ bảng này, các lần chạy V4–V6 có bốn chỗ sai về cấu hình:
+ Lượng huấn luyện ít hơn Text4Seg khoảng 1000 lần. README cũ ghi "3 epoch thường đủ cho LoRA"; nhận định này không có căn
  cứ và đã được sửa.
+ Sau khi V4 phân kỳ, tốc độ học giảm 4 lần và α giảm 2 lần, tức bước cập nhật nhỏ đi khoảng 8 lần, trong khi nguyên nhân
  phân kỳ chưa được tìm. Loss của V6 đứng ở 0,39 có thể do học quá chậm; điểm này chưa kiểm chứng.
+ bitsandbytes mặc định nén mọi lớp Linear trừ `lm_head`, nên ViT và bộ gộp token ảnh cũng bị nén 4-bit. Phần nhìn ảnh mất độ
  chính xác. Từ V8, ViT và bộ gộp giữ FP16 (`--vit-fp16`).
+ Lưới 24 × 32 dài hơn và khó hơn lưới 16 × 16 của Text4Seg. V8 dùng lưới 12 × 16, trùng lưới token ảnh của Qwen3-VL ở ảnh
  384 × 512, nên mỗi ô ứng với đúng một token ảnh.

Giới hạn "chỉ tinh chỉnh 1–2 lớp cuối" là yêu cầu của đề bài, không phải lỗi. Tuy vậy, Text4Seg gắn LoRA vào mọi lớp. Dữ liệu
vẫn là điểm chênh lớn nhất: V8 làm theo cấu hình LoRA của Text4Seg nhưng chỉ có 1299 ảnh MaSTr1325.

Về chi phí: V6 chậm hơn eWaSR-Lite khoảng 440 lần ở chế độ một ảnh (19,5 s trên GPU T4 so với 0,044 s trên Raspberry
Pi 5 + Hailo-8L). Mỗi ảnh cần sinh khoảng 150–350 token, và mỗi token là một lượt chạy cả 36 lớp của Qwen3-8B. Mô hình 8 tỉ
tham số không chạy được trên Hailo-8L.

= Giới hạn của thí nghiệm

- Lưới 24 × 32: mỗi ô khoảng 40 × 40 px ở ảnh MODS 1278 × 958, nên vật nhỏ hơn một ô bị mất dù mô hình đoán đúng. Giới
  hạn này chỉ giải thích một phần F1 thấp, vì cả mép nước (vật lớn) cũng sai 544 px.
- Mỗi cấu hình chỉ chạy một lần (seed 0). mIoU val tính trên 26 ảnh.
- Thời gian đo trên GPU T4 của Kaggle, không phải thiết bị nhúng.
- Các VLM ở báo cáo trước dùng nguyên bản và trả hộp bao, nên không cùng điều kiện với V6.

= Kết luận và việc tiếp theo

Với cấu hình của V4–V6, Qwen3-VL-8B không học được phân đoạn vật cản / nước / trời từ MaSTr1325. Lần chạy tốt
nhất (V6) đạt mIoU lưới val 28,2 % và F1 2,4 % trên tập con MODS. eWaSR-Lite INT8 trên Raspberry Pi 5 + Hailo-8L đạt
F1 92,9 % và nhanh hơn khoảng 440 lần. Cách mã hóa mask thành chữ ảnh hưởng trực tiếp tới việc huấn luyện: ghi từng ô một
ký tự làm mô hình sụp về một lớp, ghi theo đoạn thì không. Với bài toán an toàn thời gian thực trên thuyền, mạng phân
đoạn chuyên dụng vẫn là lựa chọn phù hợp.

So với Text4Seg, cấu hình này tinh chỉnh quá ít lớp, huấn luyện quá ít và nén cả ViT, nên chưa trả lời được VLM có phân
đoạn được hay không. V8 sửa ba chỗ cấu hình (LoRA mọi lớp với r 64, ViT FP16, lưới 12 × 16) và huấn luyện tối đa 8 epoch
trong giới hạn 12 giờ của Kaggle. Nếu V8 vẫn thấp, nguyên nhân còn lại chủ yếu là lượng dữ liệu (1299 ảnh so với 800 nghìn
mẫu của Text4Seg).

= Chạy lại

Commit của từng lần chạy: V5 `3b03cce`, V6 `4aa1c20`, V7 `f9eaad9`, V8 `ea2da58`.

```bash
# Kaggle: notebook từ notebooks/kaggle_vlmseg.ipynb, Add Input mastr1325 + mods-vlm-subset, GPU T4 x2, Internet On
# sửa configs/run.yaml, push, rồi Save Version → Save & Run All

# chấm trên máy (toolkit MODS trong venv riêng)
python tools/eval_mods.py --pred preds/qwen3vl8b_lora4_runs --mods-root ~/datasets/mods \
    --sequences $(cat configs/mods_vlm_subset.txt) --out-json results/qwen3vl8b_lora4_runs.json

# tự kiểm tra trên CPU với mô hình tí hon (chỉ cần file cấu hình + tokenizer của Qwen3-VL-8B-Instruct)
python tools/vlm_seg.py selftest --processor <thư mục cấu hình>
```

Output mỗi lần chạy gồm `train_log.csv`, `adapter_best/`, `masks/<seq>/<khung>.png`, `raw_*.jsonl` (câu trả lời thô) và
`timing_*.json`.

= Câu hỏi thầy có thể hỏi

/ Sao không dùng đầu phân đoạn gắn lên token ảnh?: Cách đó gần với mạng phân đoạn chuyên dụng và bỏ phần sinh chữ. Đồ án
  chọn cho VLM sinh mask dạng chữ để kiểm tra chính khả năng của VLM, đúng như đề bài.
/ Sao lưới chỉ 24 × 32?: Lưới mịn hơn làm câu trả lời dài hơn và thời gian sinh tăng theo. Lưới 48 × 64 có gấp đôi số dòng,
  nên câu trả lời dài khoảng gấp đôi. V6 đã cần 19,5 s cho một ảnh với lưới 24 × 32.
/ Sao không chạy nhiều epoch hơn?: Mỗi epoch V6 mất khoảng 20 phút trên T4 và loss đã dừng giảm từ giữa epoch 1. Thêm epoch ở
  cùng cấu hình chưa chắc thay đổi kết quả. Số lớp có LoRA là biến được kiểm tra trước.
/ Sao 4-bit?: Qwen3-VL-8B ở FP16 cần khoảng 17 GB cho trọng số, lớn hơn 14,5 GB của T4. Ở 4-bit NF4 các lớp Linear
  chiếm khoảng một phần tư, phần còn lại (embedding, lớp ra) giữ FP16.
/ Có làm sai không?: Có, về cấu hình (mục 6.2): tinh chỉnh quá ít lớp, huấn luyện quá ít, giảm tốc độ học quá nhiều sau
  V4 và để ViT bị nén 4-bit. Code đã được kiểm tra: nhãn đổi qua lại mask ↔ chữ khớp 100 %, loss tính đúng vị trí, ảnh vào
  đúng 192 token. V8 sửa các chỗ cấu hình này.
/ So với VLM nguyên bản thì sao?: VLM nguyên bản (báo cáo trước) phát hiện vật cản bằng hộp bao, đạt F1 71–92 %. Bắt VLM
  sinh mask dạng chữ khó hơn nhiều so với gọi tên và khoanh hộp vật thể.

#bibliography("refs.yml", title: "Tài liệu tham khảo")
