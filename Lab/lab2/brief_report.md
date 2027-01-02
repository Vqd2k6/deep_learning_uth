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

## 1.5. Bản nộp chính thức (`lab2_e2e_v2.ipynb`)

- **Notebook chính**: [`lab2_e2e_v2.ipynb`](./lab2_e2e_v2.ipynb) (`57` cells, `0` lỗi, `0` comment) kèm EDA tương tác [`eda_visual_v2.html`](./eda_visual_v2.html) và kết quả tại [`outputs/full/`](./outputs/full/).
- **Kết quả chính (`Tesla T4`, `44,781 train / 5,000 val / 10,000 test`, `5 epochs`, backbone đóng băng giữ `.eval()`)**:
  - So sánh Freeze: `DenseNet121` **`90.48%`** (`val`) > `ResNet18` `87.88%` (`val`) > `VGG16` `85.56%` (`val`).
  - **Model tốt nhất**: `ResNet18` mở khóa `layer4` + `fc` (`lr=1e-4`, `batch_size=64`, `RandomHorizontalFlip`) → **`94.16%` val** / **`93.46%` test accuracy**.
- **Tài liệu đi kèm**: [`docs/lab2-flow-plan.md`](./docs/lab2-flow-plan.md), [`review.md`](./review.md), [`worklog.md`](./worklog.md), [`docs/tu-van-dap-lab2.md`](./docs/tu-van-dap-lab2.md), [`docs/t6_report.md`](./docs/t6_report.md).

---

## 2. Bảng tổng hợp kết quả (`T1–T7`)

| Mã | Mô hình / Chiến lược | Biến thay đổi | Tổng / Trainable Params | Thiết bị & split | Train Loss | Val / Test Loss | Test Acc (%) | s/ep | Ghi chú |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1** | `ResNet18` (Freeze) | Baseline chuẩn (`5 ep`) | `11,181,642 / 5,130` | `Quadro T1000`, `50k/10k` | `0.3361` | `—` / `0.3763` | `86.98%` | `0.94` *(FC)* | Extract 1 lần `145.96 s`; backbone `.eval()`; Macro F1 `0.8699`. |
| **T2** | `VGG16` *(chưa xong)* | `32×32 + Norm(0.5)`, `SGD` | `134,301,514 / 40,970` | `CPU`, `50k/10k` | — | — | — | — | `VGG16_Freeze` mới chạy `Ep 1/5 Batch 1/782`; `ResNet18_Freeze` Ep 5 đạt `45.48%` (`1.5499 / 1.5715`). Cần chạy lại trên GPU. |
| **T3** | `DenseNet121` | Freeze / FT `denseblock4` (`224`, `5 ep`) | `6,964,106 / 10,250` *(Frz)* | `MPS`, `50k/10k` | `0.2728` *(Frz)* / `0.0651` *(FT)* | `—` / `0.3096` *(Frz)* · `0.2565` *(FT)* | **`89.54%`** *(Frz)* / **`92.88%`** *(FT)* | `375.3` / `379.3` | Backbone đóng băng giữ `.eval()`; `ResNet18_Freeze` đối chứng `86.96%` (`129.7 s/ep`). |
| **T4** | `MobileNetV2` / `ResNet50` | Freeze vs `ResNet18` (`224`, `5 ep`) | `2.24M / 12,810` *(MNv2)* · `23.53M / 20,490` *(R50)* | `RTX 3050`, `50k/10k` | `0.6879` *(MNv2)* / `0.4938` *(R50)* | `—` / `0.6479` *(MNv2)* · `0.5234` *(R50)* | `77.60%` *(MNv2)* / `81.91%` *(R50)* | `447.0` / `776.6` | `MobileNetV2` suy luận nhanh nhất (`1.89 ms/img`); `ResNet18` đối chứng `80.29%` (`model.train()`). |
| **T5** | `ResNet18` | Scratch / Freeze / `layer4` / Full (`5 ep`) | `11.18M` (`5,130` Frz · `8.40M` Partial) | `Tesla T4`, `50k/10k` | `0.3361` *(Frz)* / `0.0310` *(Full)* | `—` / `0.3763` *(Frz)* · `0.1909` *(Full)* | `81.04%` / `86.98%` / `91.00%` / **`94.20%`** | `179.7` / `1.77` *(FC)* / `119.7` / `175.3` | `Full` cao nhất; `Partial` đạt `93.05%` ở Ep 4; `Freeze` tổng `126.60 s` (gồm extract `117.75 s`). |
| **T6** | `ResNet18` (Freeze) | LR / Batch / Opt / Dropout / L2 (`5 ep`) | `11,181,642 / 5,130` | `Tesla T4`, `50k/10k` | `0.5660` *(Base)* / `0.6011` *(BS 32)* | `—` / `0.5827` *(Base)* · `0.5654` *(BS 32)* | `80.63%` *(Base Ep3)* / **`80.87%`** *(BS 32)* | `~113` | `lr=1e-3` > `1e-4` (`78.31%`) & `1e-2` (`79.13%` Ep4); `SGD+Mom` `80.20%`; `wd=1e-4` `80.03%`; `Dropout(0.2)` `79.84%` (`model.train()`). |
| **T7** | `ResNet18` (Freeze) | Transforms (`E0–E5`, `8 ep`) | `11,181,642 / 5,130` | `MPS`, `5k/1k/2k` (`subset`) | `0.3630` *(E0)* | `0.4552` / `0.4545` | **`84.50%`** *(E0)* | `31.8` | Chi tiết mục 3; log TensorBoard dùng `val` để tránh rò rỉ tập `test`. |

### Tổng hợp phát hiện chéo toàn nhóm (`T1–T7`)

- **Chế độ `BatchNorm2d` khi đóng băng backbone (phát hiện quan trọng nhất):** Với cùng `ResNet18` Freeze trên `50k` ảnh `224×224`, nhóm giữ backbone ở `.eval()` (**T1**: `86.98%`, **T3**: `86.96%`, **T5**: `86.98%`) cao hơn khoảng **`+6.3–6.7%`** so với nhóm gọi `model.train()` trên cả mô hình bị đóng băng (**T4**: `80.29%`, **T6**: `80.63%`), do `running_mean/var` của `BatchNorm2d` vẫn bị cập nhật ngay cả khi `requires_grad = False`.
- **So sánh kiến trúc pre-trained:** `DenseNet121 Freeze` (**T3**: `89.54%`) vượt `ResNet18 Freeze` (`86.96%`) nhưng chậm hơn `~2.9×` (`375.3` vs `129.7 s/ep` trên MPS); `DenseNet121 Finetune` đạt `92.88%` (bắt đầu overfitting khi `Train 97.76%`). Trong cùng điều kiện **T4**, `ResNet50` (`81.91%`, `23.53M`) > `ResNet18` (`80.29%`, `11.18M`) > `MobileNetV2` (`77.60%`, `2.24M`, suy luận nhanh nhất `1.89 ms/img`).
- **Chiến lược Transfer Learning (T5):** Trọng số pre-trained giúp hội tụ vượt trội — ngay Ep 1 `Full` đạt `92.91%` và `Freeze` đạt `85.37%` (đều cao hơn `Scratch` sau 5 epoch là `81.04%`). Sau 5 epoch: `Full` (`94.20%`) > `Partial layer4` (`91.00%`, đỉnh Ep 4 `93.05%`) > `Freeze` (`86.98%`, nhanh gấp `~7×` so với `Scratch`).
- **Siêu tham số & Regularization (T6):** Chi tiết trong [`docs/t6_report.md`](./docs/t6_report.md). Trong ngân sách 5 epoch, `Adam(lr=1e-3, batch_size=32)` cao nhất (`80.87%`); `lr=1e-2` dao động mạnh ở Ep 5 (`75.25%`), `lr=1e-4` học chậm (`78.31%`).
- **Tiền xử lý đầu vào (T7):** Chi tiết mục 3 bên dưới (`Resize(224)` và ImageNet `mean/std` là hai yếu tố nâng chất lượng rõ rệt nhất).

---

## 3. Báo cáo thực nghiệm T7 — Transforms & TensorBoard

**Đã thực hiện**:
- Notebook: [`submissions/t7_transforms_report_vqd2k6.ipynb`](./submissions/t7_transforms_report_vqd2k6.ipynb) (`MODE="subset"`, `5,000 train / 1,000 val / 2,000 test`, `8 epochs`, `MPS`, `PyTorch 2.13.0`).
- Chạy `6` cấu hình cô lập từng biến (`E0–E5`) với vòng lặp trực tuyến chuẩn, giữ backbone ở `.eval()` để không làm lệch `BatchNorm2d`, kiểm chứng `save/load` (`max_logit_diff = 0.0`) và trọng số backbone không đổi.
- Ghi TensorBoard tại `runs/t7_*`: `add_scalar` (`Loss/train`, `Loss/val`, `Accuracy/train`, `Accuracy/val`, `Time/epoch_sec` — dùng tập `val` tách riêng thay vì `test` để tránh rò rỉ dữ liệu kiểm thử; held-out `test` chỉ đánh giá sau khi huấn luyện), `add_graph` (`t7_graph`), `add_images` (`Samples/E0..E5`), `add_figure` (`Eval/E0_confusion_matrix`, `Eval/per_class_f1`, `Predictions/E0_baseline_and_cm`).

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
- **Sản phẩm trực quan**: [`outputs/members/t7_transforms_preview.png`](./outputs/members/t7_transforms_preview.png), [`outputs/members/t7_transforms_tb.png`](./outputs/members/t7_transforms_tb.png), [`outputs/members/t7_predictions_cm.png`](./outputs/members/t7_predictions_cm.png), [`outputs/members/t7_results.json`](./outputs/members/t7_results.json).
- **Mở TensorBoard**: `uv run tensorboard --logdir=Lab/lab2/runs/full` (hoặc `Lab/lab2/runs` để xem cả `T7`).

---

## 4. Hạn chế & Tiếp theo

- **T2 (`VGG16`):** Lượt chạy hiện tại trên CPU (`USE_SLIDE_TRANSFORM=True`, `SGD`) mới dừng ở `Ep 1/5 - Batch 1/782` — cần chạy lại trên Colab GPU với cấu hình chuẩn `224×224` + ImageNet `mean/std` + `backbone.eval()` để hoàn tất so sánh họ VGG.
- **T4 & T6 (`BatchNorm2d` mode):** Khi đóng băng backbone nên giữ tầng đóng băng ở `.eval()` thay vì gọi `model.train()` toàn mạng để tránh làm trôi `running_mean/var` và so sánh công bằng với T1/T3/T5.
- **T7 (`subset`):** Kết quả T7 chạy trên `subset` (`5k/1k/2k`, `8` epochs); đã ghi chú rõ và không trộn lẫn trực tiếp độ chính xác với các lượt `50k/10k`. Nếu cần bản mở rộng, có thể chạy `MODE="full"` và thử `padding_mode="reflect"` cho `E4`.
- **T6 (`file size`):** Notebook `t6_hyperparam_reg_AnhKhoa.ipynb` nặng `9.33 MB` do nhúng ảnh output — lưu ý cho các bài Lab sau.
