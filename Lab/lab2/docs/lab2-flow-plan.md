# Kế hoạch Lab 2 E2E — Áp dụng `flow_rules.md` (bản vừa đủ)

> **Phạm vi**: Practice 2 (slide Chapter 3, trang 23) — model pre-trained, hyperparameter, TensorBoard trên `CIFAR-10`
> **Nơi làm**: `Lab2_E2E/`, tách khỏi bài nhóm `Lab2/`. Không sửa gì trong `deep_learning_uth/`
> **Trạng thái**: đã duyệt 01/01/2027. Chốt: không di chuyển `Lab2/data/`, không export TorchScript
> **Tiêu chí lọc**: bước thuộc pipeline chuẩn thì giữ. Chỉ bỏ phần nằm ngoài pipeline hoặc không dùng để ra quyết định nào

---

## 1. Đối chiếu `flow_rules.md`

### Data prep

| Bước | Trạng thái | Làm gì trong Lab 2 |
| :--- | :---: | :--- |
| Data ingestion | Giữ | `torchvision.datasets.CIFAR10`, chỉ load `train`. `test` khóa tới mục 9 của notebook |
| Cleansing & validation | Giữ | Kiểm tra shape, dtype, cân bằng lớp, trùng tuyệt đối (`SHA-256`), near-duplicate, ảnh quá tối / cháy sáng / tương phản thấp |
| Data analysis | Giữ | **HTML Visual EDA** 5 tab + EDA ngắn trong notebook, chốt tối thiểu 3 giả thuyết trước khi train |
| Transformation | Giữ | `Resize(224)` → `ToTensor()` → `Normalize(ImageNet)`, dùng lại kết luận T7, không chạy lại 6 cấu hình cũ |
| Feature engineering | Ngầm định | CNN tự học đặc trưng, không có bước riêng |
| Data splitting | Giữ | Stratified `45k train / 5k val`, `test` giữ nguyên `10k` |

### Model creation

| Bước | Trạng thái | Làm gì trong Lab 2 |
| :--- | :---: | :--- |
| Marketplace (AI Hub) | Giữ | `torchvision.models`: `ResNet18`, `VGG16`, `DenseNet121` |
| Building a model | Giữ | In kiến trúc, đếm tham số, thay head, kiểm tra `requires_grad` |
| Training optimization | Giữ | 8 lượt chạy, mỗi lượt trả lời một câu hỏi (mục 4) |
| Model validation | Giữ | Chọn model chỉ bằng `val` |
| Training at scale | Rút gọn | Chạy thử trên MPS, chạy thật trên Colab GPU |

### Rollout

| Bước | Trạng thái | Làm gì trong Lab 2 |
| :--- | :---: | :--- |
| Monitoring & logging | Giữ | TensorBoard: `add_scalar`, `add_graph`, `add_images`, `add_figure` |
| Explainability & phân tích lỗi | Giữ | Confusion matrix, F1 từng lớp, ảnh sai tự tin nhất, so theo nhóm ảnh, Grad-CAM. Tất cả trên `val` |
| Finetune & improvements | Giữ | Đúng 1 vòng cải tiến, xuất phát từ lỗi tìm được trên `val` |
| Deploying / Serving | Rút gọn | `save/load state_dict` khớp logits + hàm `predict_image()` |
| Data versioning | Rút gọn | `SEED=42`, lưu config và chỉ số split vào JSON |

### Phần bỏ và lý do

| Bỏ | Lý do |
| :--- | :--- |
| Phễu 3 tầng, ~24 cấu hình | Là cách tối ưu ngân sách, không phải bước pipeline. `val` 512 ảnh có sai số chuẩn khoảng ±1,6 điểm %, khó phân biệt các cấu hình |
| `Union-Find` + `StratifiedGroupKFold` | Chia trước rồi loại ảnh `train` giống ảnh `val` là đủ, chỉ mất 219 ảnh (mục 3) |
| `TorchScript` / `ONNX`, latency `p50/p95` | Phục vụ hệ thống production. `save/load` và `predict_image()` đã đủ minh họa bước Deploy |
| 8 module `src/` | Một notebook dễ đọc hơn và chạy được ngay trên Colab mà không phải upload code |
| `flow_plan.md`, `checklist.md`, `viva_qa_bank.md` riêng | Trùng với file này. Câu hỏi vấn đáp đặt ở cuối từng mục trong notebook |
| Di chuyển `Lab2/data/` | Chỉ cần trỏ `DATA_DIR` về `../Lab2/data`. Notebook T7 đã nộp vẫn chạy được |

---

## 2. Cấu trúc thư mục

```text
Lab2_E2E/
├── build_eda_html.py     # Chạy trên Mac, sửa lại từ Lab1/build_eda_html.py
├── lab2_e2e.ipynb        # Notebook chính, chạy được trên MPS lẫn Colab
├── report.md             # Báo cáo ngắn
├── outputs/              # eda_visual.html, smoke/ và full/ (results.json, PNG)
└── runs/                 # Log TensorBoard, tách smoke/ và full/
```

Code giữ quy ước không comment, không docstring. Giải thích nằm ở Markdown cell.

---

## 3. Phân tích dữ liệu đầu vào

### HTML Visual EDA — `outputs/eda_visual.html`

Giữ khung 5 tab của Lab 1, đổi sang ảnh RGB, chỉ dùng ảnh `train`:

| Tab | Nội dung | Giúp quyết định |
| :--- | :--- | :--- |
| 1. Overview | Số ảnh mỗi lớp, histogram R/G/B, mean/std so với ImageNet | Chọn `Normalize` |
| 2. Sample Wall | 400 ảnh mỗi lớp, lọc theo lớp, độ sáng, độ tương phản, độ nét | Hiểu độ đa dạng trong từng lớp |
| 3. PCA 2D | Phân bố ảnh theo lớp | Xem pixel thô có tách được lớp không |
| 4. Transform Comparator | Ảnh gốc, `Resize 224`, `Normalize`, `HFlip`, `Crop` viền đen và viền `reflect` | Chọn augmentation |
| 5. Outliers & Duplicates | Ảnh tối nhất, sáng nhất, mờ nhất và các cặp near-duplicate | Quyết định làm sạch |

### Near-duplicate đã đo trên 50.000 ảnh train

| Ngưỡng cosine (pixel) | Số cặp | Số ảnh | Cặp khác nhãn |
| :---: | :---: | :---: | :---: |
| > 0,90 | 1.373 | 1.223 (2,45%) | 285 |
| > 0,95 | 227 | 412 (0,82%) | 8 |
| > 0,98 | 16 | 32 (0,06%) | 0 |

- Không có ảnh trùng tuyệt đối.
- Khoảng 0,90–0,95 vẫn còn nhiều ảnh trùng thật nhưng khác màu, lẫn với các cặp chỉ giống nền trời hoặc nền biển. Vì vậy dùng ngưỡng **0,90**, không dùng 0,95.
- Các cặp khác nhãn thường là `airplane` với ảnh khác trên nền trời, không phải dấu hiệu nhãn sai.

**Cách xử lý**: chia stratified trước, rồi loại khỏi `train` những ảnh có cosine > 0,90 với một ảnh trong `val`. Thử với `seed=42`: loại 219 ảnh `train`, xử lý 131 ảnh `val` (2,62%) có ảnh giống trong `train`. Ngưỡng 0,95 chỉ bắt được 40 ảnh `val`.

### Giả thuyết từ EDA, kiểm tra lại ở mục 8 của notebook

1. Model dựa vào nền trời / biển để nhận ra `airplane`, `ship`, `bird`. Kiểm tra bằng Grad-CAM.
2. `cat ↔ dog` vẫn là cặp nhầm nhiều nhất, như ở T7, dù pixel thô không cho thấy điều đó.
3. `automobile` và `truck` có ảnh nét và tương phản cao nhất nên F1 cao hơn nhóm động vật.

---

## 4. Các lượt chạy

Mốc chung: `CrossEntropyLoss`, `Adam`, `5` epoch, `224×224`, không augmentation, `seed=42`.

| Lượt | Cấu hình | Câu hỏi |
| :---: | :--- | :--- |
| 1 | `ResNet18` Freeze, `lr=1e-3`, `bs=64` | Mốc so sánh |
| 2 | `VGG16` Freeze | Mạng xếp chồng, rất nhiều tham số có lợi hơn không? |
| 3 | `DenseNet121` Freeze | Dense connection có lợi hơn không? |
| 4 | `ResNet18` mở `layer4 + fc`, `lr=1e-4` | Fine-tune có hơn Freeze không? |
| 5–6 | Lượt 1 với `lr=1e-4`, `lr=1e-2` | Ảnh hưởng của learning rate |
| 7–8 | Lượt 1 với `bs=32`, `bs=128` | Ảnh hưởng của batch size |
| 9 | Cải tiến từ kết quả phân tích lỗi (thêm lượt 10 nếu cần) | Giả thuyết rút ra từ lỗi có đúng không? |

- **Chỉ số ghi lại**: train/val loss, accuracy, Macro F1, tổng tham số, số tham số trainable, giây/epoch, loại thiết bị.
- **Quy tắc chọn**: theo `val` accuracy. Chênh dưới khoảng 1 điểm % thì coi như ngang nhau và chọn model nhẹ hơn.
- **Lưu ý**: lượt 4 đổi cả số tầng mở lẫn `lr`, vì fine-tune cần `lr` nhỏ. Báo cáo phải ghi rõ điều này.
- **Tùy chọn nếu dư thời gian**: `MobileNetV2`, train từ đầu, `Dropout` / `weight_decay`.

---

## 5. Khung notebook

| # | Mục | Điều kiện qua bước sau |
| :-: | :--- | :--- |
| 1 | Define (5W1H), config, chọn `cuda → mps → cpu` | In đúng thiết bị |
| 2 | Load `train`, kiểm tra và làm sạch | Đủ 50.000 ảnh, 5.000 ảnh mỗi lớp |
| 3 | EDA và giả thuyết | Có ít nhất 3 giả thuyết |
| 4 | Chia dữ liệu, transforms | `train` và `val` không trùng nhau |
| 5 | Model pre-trained, thay head | Output `(B, 10)`, backbone đã khóa |
| 6 | Chạy thử 1–2 epoch trên ít ảnh | Loss giảm, backbone không đổi khi Freeze |
| 7 | 8 lượt chạy + TensorBoard | `results.json` đủ 8 lượt |
| 8 | **Phân tích lỗi trên `val`** và vòng cải tiến | Giả thuyết ghi ra trước khi chạy lượt 9 |
| 9 | Chốt model, mở `test` **một lần** | Không chỉnh gì thêm sau bước này |
| 10 | `save/load`, `predict_image()` | Logits trước và sau khi load khớp nhau |
| 11 | Tổng kết, hạn chế | Số liệu trong `report.md` khớp `results.json` |

Cuối mỗi mục có 2–3 câu hỏi tự vấn đáp.

### Mục 8 — Phân tích lỗi sau train

1. **Lỗi nằm ở đâu**: confusion matrix và F1 từng lớp. Ở T7, lỗi lớn nhất là cặp `cat ↔ dog`.
2. **Lỗi trông thế nào**: lưới ảnh bị đoán sai với độ tự tin cao nhất.
3. **Nhóm ảnh nào yếu**: động vật so với phương tiện, ảnh tối so với ảnh sáng.
4. **Model nhìn vào đâu**: Grad-CAM trên vài ca đúng và vài ca sai.
5. **Đối chiếu EDA**: giả thuyết ở mục 3 đúng hay sai?
6. **Cải tiến**: viết giả thuyết, chạy lượt 9, so lại trên `val`.

---

## 6. Cách chạy

| Việc | Ở đâu |
| :--- | :--- |
| Tạo HTML EDA | Mac |
| Chạy thử notebook bản nhỏ | Mac, kernel `python310-mps`, tự chọn `MODE="smoke"` (512 ảnh, cỡ `48×48`) |
| Chạy thật, `MODE="full"` | Colab trong VS Code: **Select Kernel → Colab → New Colab Server → GPU** |
| Xem TensorBoard | Mac, sau khi tải `runs/` về |

- Trên Colab, đo 1 epoch `VGG16` trước vì đây là model nặng nhất. Nếu quá lâu, giảm `train` còn `10k` cho **mọi** lượt, giữ nguyên `val` và `test`.
- Ghi `results.json` sau mỗi lượt và bỏ qua lượt đã xong khi chạy lại.
- Tải `outputs/` và `runs/` về trước khi server bị xóa, hoặc mount Google Drive.
- Chỉ lưu checkpoint của model được chọn.

---

## 7. Điều kiện hoàn thành

- [ ] HTML EDA mở được, đủ 5 tab, không chứa ảnh `test`
- [ ] Đủ 3 kiến trúc, `lr` và `batch_size` mỗi loại 3 mức, so sánh Freeze với mở `layer4`
- [ ] TensorBoard có đường loss và accuracy của mọi lượt
- [ ] Phân tích lỗi thực hiện trên `val`, có Grad-CAM và 1 vòng cải tiến
- [ ] `test` chỉ mở một lần
- [ ] `report.md` ghi rõ số ảnh, thiết bị và hạn chế. Kết quả T7 để bảng riêng vì khác quy mô
