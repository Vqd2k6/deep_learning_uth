# Brief Report — Lab 2: Pre-trained Neural Network Architectures & TensorBoard

**Học phần**: `[HKI2627] - [012012710504] - Học sâu - CNS_CS1` (UTH — Nhóm 09)  
**Nguồn đề bài**: `Slide/Chapter 3 - TRAINING DEEP NEURAL NETWORKS (1).pdf` — Trang 23

---

## 1. Cấu hình Baseline chuẩn (`task.md`)

- **Dataset**: `CIFAR-10` (`3 × 32 × 32`, `10` lớp).
- **Transforms**: `Resize(224)` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
- **Mô hình**: `resnet18(weights=ResNet18_Weights.DEFAULT)`, đóng băng backbone (`11,176,512` frozen / `5,130` trainable `fc`).
- **Huấn luyện**: `CrossEntropyLoss`, `Adam(lr=1e-3)`, `batch_size=64`, `seed=42`.

---

## 2. Bảng tổng hợp kết quả (`T1–T7`)

| Mã | Mô hình / Chiến lược | Biến thay đổi | Tổng / Trainable Params | Thiết bị & split | Train Loss | Val / Test Loss | Test Acc (%) | s/ep | Ghi chú |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| T1 | `ResNet18` (Freeze) | Baseline chuẩn | `11,181,642 / 5,130` | — | — | — | — | — | — |
| T2 | `VGG16` | Kiến trúc VGG | — | — | — | — | — | — | — |
| T3 | `DenseNet121` | Kiến trúc DenseNet | — | — | — | — | — | — | — |
| T4 | `MobileNetV2` / `ResNet50` | Nhẹ vs Sâu | — | — | — | — | — | — | — |
| T5 | `ResNet18` | Scratch / Freeze / Layer4 / Full | — | — | — | — | — | — | — |
| T6 | `ResNet18` | LR / Batch / Opt / Dropout / L2 | — | — | — | — | — | — | — |
| **T7** | `ResNet18` (Freeze) | Transforms (`E0–E5`, 8 ep) | `11,181,642 / 5,130` | `MPS`, `5k/1k/2k` | `0.3630` *(E0)* | `0.4552` / `0.4545` | **`84.50%`** *(E0)* | `31.8` | Chi tiết mục 3 |

---

## 3. Báo cáo thực nghiệm T7 — Transforms & TensorBoard

**Đã thực hiện**:
- Notebook: [`submissions/t7_transforms_report_vqd2k6.ipynb`](./submissions/t7_transforms_report_vqd2k6.ipynb) (`MODE="subset"`, `5,000 train / 1,000 val / 2,000 test`, `8 epochs`, `MPS`, `PyTorch 2.13.0`).
- Chạy `6` cấu hình cô lập từng biến (`E0–E5`) với vòng lặp trực tuyến chuẩn, giữ backbone ở `.eval()` để không làm lệch `BatchNorm2d`, kiểm chứng `save/load` (`max_logit_diff = 0.0`) và trọng số backbone không đổi.
- Ghi TensorBoard tại `runs/t7_*`: `add_scalar` (`Loss/train`, `Loss/val`, `Accuracy/train`, `Accuracy/val`, `Time/epoch_sec`), `add_graph` (`t7_graph`), `add_images` (`Samples/E0..E5`), `add_figure` (`Eval/E0_confusion_matrix`, `Eval/per_class_f1`, `Predictions/E0_baseline_and_cm`).

**Kết quả thu được**:

| Mã | Resize | Normalize | Aug | Val Acc | Test Acc | Macro F1 | Log-Loss | Top-2 | ECE | Latency (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0_baseline`** | `224` | ImageNet | None | `85.60%` | **`84.50%`** | **`0.8458`** | `0.4545` | **`95.15%`** | `0.0384` | `6.316` |
| `E1_no_resize_32` | `32` | ImageNet | None | `61.60%` | `61.10%` | `0.6112` | `1.0990` | `80.70%` | `0.0299` | **`0.280`** |
| `E2_norm_05` | `224` | `(0.5)` | None | `82.60%` | `80.95%` | `0.8100` | `0.5695` | `92.80%` | `0.0503` | `4.767` |
| `E3_aug_flip` | `224` | ImageNet | `HFlip` | **`86.80%`** | `84.10%` | `0.8416` | **`0.4491`** | **`95.15%`** | `0.0348` | `4.574` |
| `E4_aug_crop_flip` | `224` | ImageNet | `Crop+HFlip` | `85.30%` | `83.45%` | `0.8347` | `0.4626` | `94.05%` | **`0.0175`** | `4.352` |
| `E5_resize_96` | `96` | ImageNet | None | `80.40%` | `79.00%` | `0.7901` | `0.6196` | `91.85%` | `0.0313` | `0.948` |

**Nhận xét chính**:
- **Dữ liệu**: `0` duplicate tuyệt đối trong `50k` train; `mean/std` thực tế của `CIFAR-10` (`[0.4925, 0.4829, 0.4470] / [0.2475, 0.2446, 0.2628]`) gần sát ImageNet.
- **`Resize`**: `32×32` làm `layer4` co còn `1×1`, giảm `23.40%` `Test Acc` so với `224×224` (`layer4 = 7×7`). Mức `96×96` (`layer4 = 3×3`) đạt `79.00%` với độ trễ thấp hơn `6.7×`.
- **`Normalize`**: ImageNet chuẩn hơn `(0.5, 0.5, 0.5)` (`+3.55%` `Test Acc`, `Log-Loss` `0.4545` vs `0.5695`).
- **`Augmentation`**: `HFlip` đạt `Val Acc` (`86.80%`) và `Log-Loss` (`0.4491`) tốt nhất; `Crop+HFlip` đạt `ECE` tốt nhất (`0.0175`), viền đen mặc định `padding=4` kéo nhẹ `Test Acc` xuống `83.45%`.
- **Lỗi chính (`E0_baseline`)**: cặp `cat` (`F1=0.747`) ↔ `dog` (`F1=0.793`, `15%` mẫu `dog` đoán thành `cat`); nhóm phương tiện đạt `F1` `0.897–0.921`.
- **Sản phẩm trực quan**: [`outputs/t7_transforms_preview.png`](./outputs/t7_transforms_preview.png), [`outputs/t7_transforms_tb.png`](./outputs/t7_transforms_tb.png), [`outputs/t7_predictions_cm.png`](./outputs/t7_predictions_cm.png), [`outputs/t7_results.json`](./outputs/t7_results.json).
- **Mở TensorBoard**: `tensorboard --logdir=Lab/lab2/runs`.

---

## 4. Hạn chế & Tiếp theo

- Kết quả T7 hiện chạy trên `subset` (`5k/1k/2k`, `8` epochs); cần chạy lại `MODE="full"` (`45k/5k/10k`, có thể thử `padding_mode="reflect"` cho `E4`) trên GPU trước khi ghép so sánh chính thức với bảng `50k/10k` của **T1–T6**.
- Chờ số liệu PR của **T1–T6** để hoàn thiện bảng mục 2.
