# Phân Công & Kế Hoạch Thực Hiện — Lab 2 (Pre-trained Models & TensorBoard)

> **Nguồn đề bài**: `Slide/Chapter 3 - TRAINING DEEP NEURAL NETWORKS (1).pdf` — Trang 23 *(tham khảo thêm trang 21: Fine-tuning, trang 22: Regularization, trang 24: Ví dụ CIFAR-10)*  
> **Phân tích đề bài & bẫy kỹ thuật**: [`Lab/lab2/README.md`](./README.md)  
> **Mô hình làm việc**: **Tất cả tự code Baseline chuẩn (`ResNet18` Freeze + TensorBoard) + 1 hướng chuyên sâu → Mở Pull Request → Discussion → Lead chốt bản cuối.**  
> **Bản nộp chính đã chốt**: [`lab2_e2e_v2.ipynb`](./lab2_e2e_v2.ipynb) (`93.46% test accuracy`) · Toàn bộ notebook `T1–T7` (gồm `T2`) đã gom gọn trong [`submissions/`](./submissions/).

---

## 1. Cấu hình Baseline chuẩn (cả nhóm khóa chung để so sánh công bằng)

Do Lab 2 dùng mạng CNN lớn (chi phí tính toán cao hơn Lab 1 rất nhiều), mọi thành viên thống nhất dùng **chung bộ mốc chuẩn** dưới đây trước khi thay đổi đúng biến thuộc task mình phụ trách:

| Hạng mục | Giá trị Baseline chuẩn |
| :--- | :--- |
| **Tập dữ liệu** | `CIFAR-10` (`train`: 50.000 ảnh, `test`: 10.000 ảnh, ảnh màu `3 × 32 × 32`, 10 lớp) |
| **Môi trường khuyến nghị** | **Google Colab (T4 GPU)** hoặc GPU CUDA/MPS local *(nếu bắt buộc dùng CPU hoặc giảm số mẫu `subset`, phải ghi rõ số lượng ảnh & thiết bị khi báo cáo — không trộn lẫn với bảng full dataset)* |
| **Transforms** | `Resize(224)` → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` *(chuẩn ImageNet)* |
| **Mô hình mốc** | `resnet18` (`weights=ResNet18_Weights.DEFAULT`) — **không dùng** `pretrained=True` |
| **Chiến lược Transfer Learning** | **Feature Extraction**: đặt `requires_grad = False` toàn bộ backbone, thay `model.fc` thành `Linear(in_features → 10)` |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss` |
| **Optimizer** | `Adam` *(chỉ truyền các tham số `requires_grad=True`)* |
| **Learning Rate** | `1e-3` *(với Fine-tuning ở T5/mở rộng có thể hạ xuống `1e-4`)* |
| **Batch Size** | `64` |
| **Epochs** | `5` *(đủ thấy xu hướng hội tụ trên GPU mà không quá tốn thời gian khi chạy nhiều lần)* |
| **Random Seed** | `42` |
| **TensorBoard Log** | `Lab/lab2/runs/<ma-task>_<ten-thi-nghiem>` — bắt buộc ghi `Loss/train`, `Loss/test`, `Accuracy/train`, `Accuracy/test` theo epoch |
| **Metrics bắt buộc** | Tổng tham số, số tham số trainable, `Train Loss`, `Test Loss`, `Test Accuracy (%)`, thời gian/epoch (giây), loại GPU/CPU đã chạy |

> **Lưu ý quy tắc repo (`AGENTS.md`)**: Tự code tay, **code cell hoàn toàn không có comment/docstring** (dùng Markdown cell để giải thích), và luôn bật đúng `model.train()` khi huấn luyện, `model.eval()` + `torch.no_grad()` khi đánh giá.

---

## 2. Bảng Pick Nhiệm Vụ (7 thành viên)

Mỗi thành viên điền **Họ tên / Tên nhánh** vào **1 dòng** và cập nhật trạng thái (`Trống` → `Đã nhận` → `Đang làm` → `Đã mở PR`).

| Mã | Vai trò / Chủ đề chuyên sâu | Phạm vi thực nghiệm & Câu hỏi cần đào sâu | Đầu ra mang tới buổi Discussion | Họ tên / Branch | Trạng thái |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **T1** | **Lead: Baseline chuẩn (`ResNet18`), Đếm tham số & Chốt bản cuối** | Hoàn thiện baseline chuẩn `ResNet18` (Freeze) có TensorBoard sạch; kiểm chứng `requires_grad` trước/sau freeze, đo tốc độ inference, kiểm tra tính tái lập (`seed`). Review PR của T2–T7 và tổng hợp bản final trên `main` (chọn bản sạch nhất, không merge trực tiếp JSON 7 notebook). | Notebook baseline chuẩn + ảnh TensorBoard baseline + bản final chốt trên `main` | Trần Thanh Thuận / `lab2/t1-baseline-thuan31122026` | `Đã merge` |
| **T2** | **Kiến trúc Pre-trained: Họ VGG (`VGG16` / `VGG16-BN`)** | Khám phá cấu trúc `vgg16`, adapt `model.classifier[6]`, đếm số tham số khổng lồ (~138M) so với `ResNet18` (~11M). Chạy **Freeze** (và thử **Fine-tune** block cuối nếu GPU cho phép). Phân tích lý do VGG tốn bộ nhớ/thời gian nhưng độ chính xác ra sao. | Bảng so sánh `VGG16` vs `ResNet18` (params, time/epoch, VRAM, accuracy) + ảnh TensorBoard + kết luận | Cao Hoàng Long / `Lab/lab2/t2_Pre-trained_Cao-Long` | `Chưa hoàn tất (CPU)` |
| **T3** | **Kiến trúc Pre-trained: Họ DenseNet (`DenseNet121`)** | Khám phá cấu trúc `densenet121`, adapt `model.classifier`. Tìm hiểu cơ chế *dense connections* (ghép nối đặc trưng qua các layer). Chạy **Freeze** (và thử mở khóa `denseblock4` nếu kịp). So sánh hiệu năng và tốc độ với `ResNet18` trên TensorBoard. | Bảng so sánh `DenseNet121` vs `ResNet18` + ảnh TensorBoard + giải thích kiến trúc | hiencutty-code / `lab2/t3-densenet-hiencutty-code` | `Đã merge` |
| **T4** | **Kiến trúc Pre-trained: Nhẹ vs Sâu (`MobileNetV2` & `ResNet50`)** | Adapt `mobilenet_v2` (`model.classifier[1]`, gọn nhẹ ~3.5M params) và `resnet50` (`model.fc`, sâu ~25.6M params) ở chế độ Freeze *(nếu GPU hạn chế có thể tập trung kỹ 1 mạng và ghi chú rõ)*. Đánh đổi **Accuracy vs Params vs Thời gian train/inference** — gợi ý chọn model cho bài toán thực tế. | Bảng đánh đổi Accuracy/Params/Tốc độ + ảnh TensorBoard + kết luận ngắn | tiendung246206 / `lab2/t4-mobilenet-resnet50-tiendung246206` | `Đã merge` |
| **T5** | **Chiến lược Transfer Learning (Scratch vs Freeze vs Fine-tune)** | Cố định `ResNet18`, so sánh 4 chế độ: (1) **Train từ đầu** (`weights=None`), (2) **Freeze toàn bộ** (chỉ `fc`), (3) **Partial Fine-tuning** (mở khóa `layer4` + `fc`, `lr` nhỏ), (4) **Full Fine-tuning** (mở toàn bộ mạng). Giải thích vai trò pre-trained weights và rủi ro *catastrophic forgetting*. | Bảng + biểu đồ TensorBoard chồng 4 đường loss/acc + phân tích tốc độ hội tụ & overfitting | Thu Hằng / `lab2/t5-finetune-strategy-thuhang` | `Đã merge` |
| **T6** | **Hyperparameters & Regularization (Slide trang 22–23)** | Cố định `ResNet18` (Freeze hoặc mở `layer4` để dễ quan sát overfitting), **chỉ đổi 1 yếu tố mỗi lần chạy**: `lr` (`1e-4`, `1e-3`, `1e-2`), `batch_size` (`32`, `64`, `128`), optimizer (`SGD + Momentum` vs `Adam`/`AdamW`), và Regularization (`Dropout(0.2/0.5)` trước lớp cuối, `weight_decay`). | Bảng số liệu + ảnh TensorBoard từng nhóm biến + nhận xét tác động chống overfitting | Anh Khoa / `lab2/t6-hyperparam-reg-AnhKhoa` | `Đã merge` |
| **T7** | **Transforms / Preprocessing, TensorBoard nâng cao & Brief Report** | Cố định `ResNet18` Freeze, so sánh: `32×32` không resize (như slide trang 24) vs `224×224`, `Normalize(0.5)` vs ImageNet mean/std, và thử thêm augmentation nhẹ (`RandomHorizontalFlip`/`RandomCrop`). Chuẩn hóa cách log TensorBoard (`add_scalar`, `add_graph`, `add_images` ảnh dự đoán đúng/sai), gom kết quả T1–T6 viết **`brief_report.md`**. | Bảng so sánh transforms + ảnh TensorBoard (graph/images/curves) + `Lab/lab2/brief_report.md` | vqd2k6 / `lab2/t7-transforms-report-vqd2k6` | `Đã merge` |

---

## 3. Quy ước Git & Tổ chức file (rút kinh nghiệm từ Lab 1 để hết conflict)

1. **Tên nhánh — CHỮ THƯỜNG toàn bộ**, tách mới từ `main`:
   Định dạng: `lab2/<mã-task>-<chủ-đề>-<github-username>`
   - **T1:** `lab2/t1-baseline-<username>`
   - **T2:** `lab2/t2-vgg-<username>`
   - **T3:** `lab2/t3-densenet-<username>`
   - **T4:** `lab2/t4-mobilenet-resnet50-<username>`
   - **T5:** `lab2/t5-finetune-strategy-<username>`
   - **T6:** `lab2/t6-hyperparam-reg-<username>`
   - **T7:** `lab2/t7-transforms-report-<username>`
   - *Không viết hoa `Lab2/` và không tạo nhánh tên đúng là `lab2` (tránh lỗi case-insensitive trên macOS/Windows).*
2. **Mỗi người nộp 1 file notebook RIÊNG** — **KHÔNG sửa chung 1 file notebook như Lab 1**:
   - Đặt tại: `Lab/lab2/submissions/<mã-task>_<chủ-đề>_<username>.ipynb`  
     *(ví dụ: `Lab/lab2/submissions/t2_vgg_vqd2k6.ipynb`)*
   - Trước khi commit, chạy **`Restart & Run All`** sạch sẽ từ đầu đến cuối để output hiển thị đủ.
   - *(Định dạng bản nộp cuối trên `main` — notebook `.ipynb` hay script `.py` thay `pretrained_models.py` — sẽ được chốt trong buổi Discussion.)*
3. **Đặt tên ảnh biểu đồ TensorBoard & kết quả có tiền tố mã task** trong `Lab/lab2/outputs/`:
   - `t1_baseline_tb.png`
   - `t2_vgg_tb.png`
   - `t3_densenet_tb.png`
   - `t4_mobilenet_resnet50_tb.png`
   - `t5_finetune_tb.png`
   - `t6_hyperparam_reg_tb.png`
   - `t7_transforms_tb.png` *(kèm ảnh minh họa graph / sample predictions nếu có)*
4. **CẤM upload file nặng lên Git** (đặc biệt **không dùng nút Upload trên GitHub web**, vì sẽ bỏ qua `.gitignore`):
   - Không commit thư mục dữ liệu `CIFAR-10` (`**/data/*`).
   - Không commit trọng số `.pth`, `.pt`, `.ckpt`.
   - Không commit event files thô trong `Lab/lab2/runs/` (`.gitignore` đã chặn sẵn) — hãy mở `uv run tensorboard --logdir=Lab/lab2/runs` rồi **chụp màn hình biểu đồ rõ nét** lưu vào `Lab/lab2/outputs/`.
5. **Không push thẳng lên `main`**:
   - Tất cả mở **Pull Request** từ nhánh `lab2/...` vào `main` (vì mỗi người nằm ở file riêng trong `submissions/` và `outputs/` nên sẽ không bị conflict JSON).
   - **Chỉ sửa đúng dòng của mình** trong `Lab/lab2/task.md` (hoặc gửi kết quả trong mô tả PR để T1/T7 cập nhật bảng tập trung cho đỡ conflict).

---

## 4. Quy trình & Buổi Discussion

1. **Bước 1 — Pick task & chuẩn bị**: Điền tên vào bảng mục 2, tạo nhánh `lab2/...` từ `main` mới nhất.
2. **Bước 2 — Code Baseline + Thử nghiệm chuyên sâu**: Chạy `ResNet18` Freeze mốc chuẩn → chạy các thí nghiệm thuộc task → chụp biểu đồ TensorBoard vào `Lab/lab2/outputs/` → điền số liệu vào mục 5 → mở PR.
3. **Bước 3 — Buổi Discussion (~45–60 phút)**:
   - Mỗi người trình bày **5 phút**: cấu hình đã thử, ảnh chụp TensorBoard, bài học kỹ thuật và hạn chế gặp phải.
   - Cả nhóm chọn cấu hình tốt nhất & đánh giá công bằng giữa `VGG`, `DenseNet`, `MobileNetV2`, `ResNet` để chốt vào bản báo cáo cuối.
4. **Bước 4 — Chốt & Nộp**:
   - **T1** review PR, kiểm tra bản final sạch sẽ trên `main` (không dính `.pth` / `data/` / `runs/` thô).
   - **T7** hoàn thiện `Lab/lab2/brief_report.md` từ số liệu T1–T6 và gửi T1 duyệt.

---

## 5. Mẫu bảng ghi kết quả cho buổi Discussion

| Mã | Mô hình / Chiến lược | Biến thay đổi | Tổng params / Trainable | Thiết bị & `n_train` | Train Loss | Test Loss | Test Acc (%) | Thời gian/epoch (s) | Nhận xét chính |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| T1 | `ResNet18` (Freeze) | Baseline chuẩn mục 1 | `11.181.642 / 5.130` | `Quadro T1000`, `50.000` | `0.3361` | `0.3763` | `86.98` | `0.94` *(FC)* | Backbone `.eval()`, trích xuất 1 lần `145.96 s`. Macro F1 `0.8699`. |
| T2 | `VGG16` *(chưa xong)* | `32×32 + Norm(0.5)`, `SGD` | `134.301.514 / 40.970` | `CPU`, `50.000` | — | — | — | — | `VGG16_Freeze` mới dừng ở `Ep 1/5 Batch 1/782`; `ResNet18_Freeze` Ep 5 đạt `45.48%` (`1.5499 / 1.5715`, `67.02 s`). Cần chạy lại trên GPU. |
| T3 | `DenseNet121` | Freeze / Finetune `denseblock4` vs `ResNet18` (`224`, `5 ep`) | `6.964.106 / 10.250` *(Freeze)* | `MPS`, `50.000` | `0.2728` *(Frz)* / `0.0651` *(FT)* | `0.3096` *(Frz)* / `0.2565` *(FT)* | **`89.54`** *(Frz)* / **`92.88`** *(FT)* | `375.3` *(Frz)* / `379.3` *(FT)* | Backbone `.eval()` ở tầng đóng băng; `ResNet18_Freeze` đối chứng `86.96%` (`129.7 s/ep`). FT overfitting nhẹ (`Train 97.76%`). |
| T4 | `MobileNetV2` / `ResNet50` | Freeze vs `ResNet18` (`224`, `5 ep`) | `2.236.682 / 12.810` *(MNv2)* · `23.528.522 / 20.490` *(R50)* | `RTX 3050`, `50.000` | `0.6879` *(MNv2)* / `0.4938` *(R50)* | `0.6479` *(MNv2)* / `0.5234` *(R50)* | `77.60` *(MNv2)* / `81.91` *(R50)* | `447.0` *(MNv2)* / `776.6` *(R50)* | `MobileNetV2` nhanh nhất (`1.89 ms/img`); `ResNet18` đối chứng `80.29%` (`533.5 s/ep`). Thấp hơn T1/T3/T5 do `model.train()` khi freeze. |
| T5 | `ResNet18` | Scratch / Freeze / `layer4` / Full (`5 ep`) | `11.181.642` (`5.130` Frz · `8.398.858` Partial) | `Tesla T4`, `50.000` | `0.3361` *(Frz)* / `0.0310` *(Full)* | `0.3763` *(Frz)* / `0.1909` *(Full)* | `81.04` / `86.98` / `91.00` / **`94.20`** | `179.7` / `1.77 (FC)` / `119.7` / `175.3` | `Full` cao nhất (`94.20%`, Ep 1 đạt `92.91%`); `Partial` đạt `93.05%` ở Ep 4; `Freeze` nhanh nhất (`126.60 s` gồm extract `117.75 s`). |
| T6 | `ResNet18` (Freeze) | LR / Batch / Opt / Dropout / `weight_decay` (`5 ep`) | `11.181.642 / 5.130` | `Tesla T4`, `50.000` | `0.5660` *(Base)* / `0.6011` *(BS 32)* | `0.5827` *(Base)* / `0.5654` *(BS 32)* | `80.63` *(Base Ep3)* / **`80.87`** *(BS 32)* | `~113` | `lr=1e-3` cân bằng hơn `1e-4` (`78.31%`) và `1e-2` (`79.13%` Ep4). `SGD+Mom` `80.20%`, `wd=1e-4` `80.03%`, `Dropout(0.2)` `79.84%`. Dùng `model.train()` khi freeze. |
| T7 | `ResNet18` (Freeze) | Resize (`32/96/224`), Norm (`0.5`/ImageNet), Aug (`HFlip`/`Crop+HFlip`), `8 ep` | `11.181.642 / 5.130` | `MPS`, `5.000` (`subset`) | `0.3630` *(E0)* | `0.4545` *(E0)* | `84.50` *(E0)* | `31.8` | Backbone `.eval()`; `32×32` giảm `-23.40%`; ImageNet norm `+3.55%`; `HFlip` tốt nhất Val (`86.80%`). Chi tiết: `brief_report.md`. |

---

## 6. Checklist hoàn thành Lab 2

- [x] Tất cả 7 thành viên đã có nhánh / bài nộp (`T1, T3–T7` đã merge; `T2` đã merge bản nháp CPU, chưa hoàn tất `VGG16_Freeze`).
- [x] Mỗi thành viên có file riêng trong `Lab/lab2/submissions/` (bản chính chốt: `Lab/lab2/lab2_e2e_v2.ipynb`, `0` lỗi, `0` comment).
- [x] Có đủ ảnh chụp biểu đồ TensorBoard so sánh (`Loss`, `Accuracy`) trong `Lab/lab2/outputs/members/` và ảnh nhúng + `outputs/full/` của bản chính `v2`.
- [x] Repo **không** dính `data/`, `.pth`/`.pt`, hay log thô trong `runs/` (log được giữ local tại `Lab/lab2/runs/`).
- [x] Đã tổng hợp bảng mục 5, hoàn thiện `Lab/lab2/brief_report.md` và ghi nhật ký tại `Lab/lab2/docs/worklog.md`.
- [ ] Merge **PR #11** (`lab2/final-v2-vqd2k6` → `main`) để chốt bản final trên `main`.
