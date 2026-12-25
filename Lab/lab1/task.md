# Phân Công & Kế Hoạch Thực Hiện — Lab 1 (FashionMNIST Classification)

> **Nguồn đề bài**: `Slide/Chapter 2 - ARTIFICIAL NEURAL NETWORKS.pdf` — Trang 19  
> **Hướng dẫn kỹ thuật**: [`Lab/lab1/README.md`](./README.md)  
> **Mô hình làm việc**: **Tất cả tự code Baseline cá nhân + 1 hướng thử nghiệm chuyên sâu → Discussion → TV1 merge chốt bản cuối.**

---

## 1. Cấu hình Baseline chuẩn (cả nhóm dùng chung để so sánh công bằng)

Mỗi thành viên tự code tay bản baseline trên nhánh task tách từ `main` (`lab1/<mã-task>-<chủ-đề>-<github-username>`, chi tiết ở mục 3) theo đúng thông số dưới đây trước khi mở rộng sang phần thử nghiệm chuyên sâu (chỉ thay đổi đúng biến thuộc phần mình phụ trách):

| Hạng mục | Giá trị Baseline chuẩn |
| :--- | :--- |
| **Tập dữ liệu** | `FashionMNIST` (`train`: 60.000 ảnh, `test`: 10.000 ảnh, kích thước `1 × 28 × 28`, 10 lớp) |
| **Transform** | `ToTensor()` (chưa thêm `Normalize` ở bản baseline) |
| **Kiến trúc mạng (MLP)** | `Flatten(784)` → `Linear(784 → 256)` → `ReLU` → `Linear(256 → 128)` → `ReLU` → `Linear(128 → 10)` |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss` |
| **Optimizer** | `SGD` (`momentum = 0`) |
| **Learning Rate** | `0.01` |
| **Batch Size** | `64` |
| **Epochs** | `10` |
| **Random Seed** | `42` |
| **Metrics bắt buộc** | `Train Loss`, `Test Loss`, `Test Accuracy (%)`, thời gian huấn luyện (giây), kiểm tra `save/load state_dict` |

> **Lưu ý quy tắc repo (`AGENTS.md`)**: Tự code tay (không sao chép nguyên bản), giữ **code cell hoàn toàn không có comment/docstring** (dùng Markdown cell để giải thích), và chạy trên kernel `.venv` của dự án (chạy `uv sync` rồi mở bằng VS Code / `uv run jupyter lab Lab/lab1/fashion_mnist.ipynb` hoặc Google Colab nếu cần GPU).

---

## 2. Bảng Pick Nhiệm Vụ (7 thành viên)

Mỗi thành viên điền **Họ tên / Tên nhánh GitHub** vào **1 dòng** và đổi trạng thái sang `Đã nhận` → `Đang làm` → `Sẵn sàng Discussion`.

| Mã | Vai trò / Chủ đề chuyên sâu | Phạm vi thử nghiệm & Câu hỏi cần tìm hiểu kỹ | Đầu ra mang tới buổi Discussion | Họ tên / Branch | Trạng thái |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **T1** | **Trưởng nhóm: Baseline chuẩn, Save/Load & Merge cuối** | Hoàn thiện baseline sạch để làm mốc chuẩn; kiểm tra tính tái lập (`seed`), so sánh chạy CPU vs GPU (`device`), xác minh đầu ra trước và sau `save/load state_dict`, đo kích thước file checkpoint. Chịu trách nhiệm review các nhánh và chốt notebook cuối vào `main`. | Baseline chuẩn + kiểm chứng Save/Load + bản cuối (`Lab/lab1/fashion_mnist.ipynb`) | | `Trống` |
| **T2** | **Optimizer** | So sánh `SGD`, `SGD + Momentum` (vd: `0.9`), `Adam`, `AdamW` trên cùng kiến trúc & số epochs. Tìm hiểu cơ chế cập nhật trọng số, vai trò của momentum và adaptive learning rate, tốc độ hội tụ và độ dao động của loss. | Bảng số liệu + biểu đồ loss so sánh các optimizer + kết luận ngắn | Cao Hoàng Long | Đánh giá bài |
| **T3** | **Learning Rate & LR Scheduler** | Thử nghiệm `lr` quá nhỏ / vừa / quá lớn (vd: `1e-4`, `1e-3`, `1e-2`, `1e-1`) và thử thêm ít nhất 1 scheduler (vd: `StepLR` hoặc `CosineAnnealingLR`). Phân tích hiện tượng hội tụ chậm, dao động quanh cực tiểu, hoặc phân kỳ (`loss` nổ). | Bảng số liệu + biểu đồ loss theo từng `lr`/scheduler + kết luận ngắn | | `Trống` |
| **T4** | **Kiến trúc mạng & Hàm kích hoạt** | So sánh độ sâu (1 / 2 / 3 tầng ẩn), độ rộng (vd: `64`, `256`, `512` neuron) và ít nhất 2–3 hàm kích hoạt (`ReLU`, `GELU`, `Sigmoid`/`Tanh`). Đếm tổng số tham số của mỗi cấu hình, phân tích đánh đổi giữa capacity, accuracy và thời gian huấn luyện. | Bảng số liệu (kèm số tham số) + biểu đồ loss + kết luận ngắn | | `Trống` |
| **T5** | **Batch Size, Epochs & Overfitting** | So sánh `batch_size` (`32`, `64`, `128`, `256`) và tăng số `epochs` (vd: `10`, `20`, `30`) để quan sát khoảng cách giữa `Train Loss` và `Test Loss`. Tìm hiểu ảnh hưởng của batch size tới nhiễu gradient, khả năng tổng quát hóa và tốc độ/epoch. | Bảng số liệu + biểu đồ Train vs Test Loss chỉ rõ điểm overfitting + kết luận ngắn | Trần Thanh Thuận / lab1/t5-batch-epoch-Thuan25122026 | Sẵn sàng Discussion |
| **T6** | **Transforms (Normalization) & Regularization** | So sánh chỉ `ToTensor()` với có thêm `Normalize` (vd: mean/std chuẩn `[0.5]` hoặc tính từ tập `train`). Thử thêm `Dropout` (vd: `0.2`, `0.5`) và/hoặc `weight_decay` (L2). Giải thích vì sao chuẩn hóa đầu vào giúp tối ưu tốt hơn và cách regularization giảm overfitting. | Bảng số liệu + biểu đồ Train/Test Loss so sánh trước–sau + kết luận ngắn | Nguyễn Khánh Hiền / lab1/t6-norm-reg-hiencutty-code | Đang làm |
| **T7** | **Đánh giá chi tiết, Trực quan hóa & Tổng hợp Report** | Tự làm baseline + phân tích sâu chất lượng dự đoán trên tập test: xây dựng chuẩn vẽ `loss_curve.png` và `predictions_vs_actual.png`, thống kê các cặp lớp mô hình dễ nhầm nhất (vd: `Shirt` vs `T-shirt/top` / `Pullover` / `Coat`, dùng bảng/confusion matrix nếu phù hợp). Gom số liệu từ T1–T6 để hoàn thiện **brief report**. | `loss_curve.png`, `predictions_vs_actual.png` + phân tích lỗi theo lớp + bản nháp brief report | | `Trống` |

---

## 3. Quy trình làm việc & Quy ước Git (tránh conflict)

1. **Tạo nhánh task mới từ `main`** *(áp dụng thử nghiệm cho Lab 1)* theo định dạng chữ thường kebab-case `lab1/<mã-task>-<chủ-đề>-<github-username>`:
   - **T1:** `lab1/t1-baseline-<username>`
   - **T2:** `lab1/t2-optimizer-<username>`
   - **T3:** `lab1/t3-lr-<username>`
   - **T4:** `lab1/t4-arch-<username>`
   - **T5:** `lab1/t5-batch-epoch-<username>`
   - **T6:** `lab1/t6-norm-reg-<username>`
   - **T7:** `lab1/t7-eval-report-<username>`
   - Lưu ý: không tạo nhánh tên đúng là `lab1` để tránh xung đột với tiền tố `lab1/`.
2. **Đặt tên file kết quả riêng khi chưa merge**: không ghi đè trực tiếp `Lab/lab1/outputs/loss_curve.png` ở nhánh riêng khi gửi hình so sánh — gợi ý đặt tên theo tiền tố mã task:
   - `Lab/lab1/outputs/t2_optimizer_loss.png`
   - `Lab/lab1/outputs/t3_lr_loss.png`
   - `Lab/lab1/outputs/t4_arch_loss.png`
   - `Lab/lab1/outputs/t5_batch_epoch_loss.png`
   - `Lab/lab1/outputs/t6_norm_reg_loss.png`
   - `Lab/lab1/outputs/t7_confusion_or_errors.png`
3. **Push nhánh task** lên `origin` và điền kết quả vào bảng mục 4 **trước buổi Discussion**.
4. **Buổi Discussion (~45–60 phút)**:
   - Mỗi người trình bày **5 phút**: demo ngắn baseline của mình → giải thích lý thuyết phần chuyên sâu → show số liệu, biểu đồ và bài học rút ra.
   - Cả nhóm thống nhất: bản baseline nào sạch/dễ đọc nhất + cấu hình siêu tham số tốt nhất (kết hợp phát hiện từ T2–T6) để chạy lại kiểm chứng làm bản cuối.
   - **Biểu quyết quy ước Git sau merge**: thống nhất giữ nguyên nhánh cũ / gắn tag làm bằng chứng đóng góp hay xóa nhánh task đã merge, và có nhân rộng quy ước này cho `lab2/`, `lab3/`, `coursework/`, `presentation/` hay không.
5. **Merge & chốt bản cuối**:
   - **T1** không merge trực tiếp JSON của 7 file `.ipynb` với nhau; thay vào đó chọn **1 bản notebook sạch nhất**, cập nhật cấu hình tối ưu nhóm đã chốt vào `Lab/lab1/fashion_mnist.ipynb` trên `main`, bấm **`Restart & Run All`** sạch sẽ từ đầu đến cuối rồi commit để xuất `outputs/loss_curve.png`, `outputs/predictions_vs_actual.png` và checkpoint chuẩn.
   - **T7** hoàn thiện báo cáo ngắn gọn (brief report) từ bảng tổng hợp của cả 7 thành viên và gửi T1 review trước khi nộp.

---

## 4. Mẫu bảng ghi kết quả cho buổi Discussion

Mỗi thành viên điền các dòng thực nghiệm của mình trước khi họp (giữ nguyên cột để T7 dễ tổng hợp):

| Mã | Biến thay đổi | Giá trị thử nghiệm | Train Loss (cuối) | Test Loss (tốt nhất / cuối) | Test Accuracy (%) | Thời gian (s) | Nhận xét chính |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| T1 | Baseline | Config chuẩn mục 1 | — | — | — | — | — |
| T2 | | | — | — | — | — | — |
| T3 | | | — | — | — | — | — |
| T4 | | | — | — | — | — | — |
| T5 | `batch_size` (`epochs=10`) | `32` | `0.3706` | `0.4209` | `85.37%` | `76.62` | Nhiều bước cập nhật nhất (`1875`/ep), hội tụ nhanh & Acc cao nhất sau 10 ep |
| T5 | `batch_size` (`epochs=10`) | `64` (Baseline) | `0.4266` | `0.4877` | `82.93%` | `63.30` | Cân bằng giữa tốc độ (`6.33s`/ep) và độ chính xác (`938` bước/ep) |
| T5 | `batch_size` (`epochs=10`) | `128` | `0.4869` | `0.5093` | `82.09%` | `56.78` | Tốc độ nhanh hơn (`5.68s`/ep) nhưng giảm còn `469` bước cập nhật/ep |
| T5 | `batch_size` (`epochs=10`) | `256` | `0.6010` | `0.6101` | `78.84%` | `53.52` | Nhanh nhất (`5.35s`/ep) nhưng quá ít bước (`235`/ep) ở `lr=0.01` làm hội tụ chậm |
| T5 | `epochs` (`batch_size=64`) | `20` / `30` / `50` | `0.3613` / `0.3186` / `0.2600` | `0.4103` / `0.3853` / `0.3404` | `85.60%` / `86.36%` / `88.02%` | `~127` / `~190` / `~317` | Test Loss giảm đều nhưng khoảng hở `Gap` nới dần từ `+0.049` lên `+0.080` |
| T5 | `epochs` (`batch_size=32`) | `20` / `30` / `50` | `0.2969` / `0.2522` / `0.1880` | `0.3560` / `0.3307` / `0.3241` (đáy Ep 40) | `87.27%` / `88.20%` / `88.99%` | `~153` / `~230` / `~383` | Sau **Epoch 40**, Test Loss bão hòa/nhích tăng trong khi Train Loss vẫn giảm sâu (`Gap` tăng vọt lên `+0.1361` -> dấu hiệu Overfitting) |
| T6 | | | — | — | — | — | — |
| T7 | Error analysis | Top các cặp lớp nhầm | — | — | — | — | — |

---

## 5. Checklist hoàn thành & Sản phẩm cần nộp

- [ ] Tất cả 7 thành viên đã push nhánh task theo đúng quy ước `lab1/<mã-task>-<chủ-đề>-<username>` (chạy được baseline + phần thử nghiệm chuyên sâu).
- [ ] Code cell không chứa comment/docstring thừa, tên biến/hàm rõ nghĩa, giải thích bằng Markdown cell và đã chạy sạch `Restart & Run All`.
- [ ] Đã tổ chức buổi Discussion và ghi nhận kết luận cấu hình tốt nhất.
- [ ] Bản cuối trên `main` có đủ 4 deliverables theo Slide trang 19:
  - [ ] Jupyter Notebook (`Lab/lab1/fashion_mnist.ipynb`).
  - [ ] Báo cáo ngắn (*brief report*) tổng hợp thử nghiệm hyperparameters của 7 thành viên.
  - [ ] Biểu đồ Loss (`Lab/lab1/outputs/loss_curve.png`).
  - [ ] Ảnh đối chiếu nhãn dự đoán và thực tế (`Lab/lab1/outputs/predictions_vs_actual.png`).
