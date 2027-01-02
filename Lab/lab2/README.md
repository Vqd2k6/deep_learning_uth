# Lab 2 (Practice 2): Pre-trained Neural Network Architectures & TensorBoard

> **Nguồn đề bài**: `Slide/Chapter 3 - TRAINING DEEP NEURAL NETWORKS (1).pdf` — Trang 23 (*Practice 2*; trang 21: *Fine-tuning*, trang 22: *Regularization*, trang 24: *Ví dụ CIFAR-10*)

![Đề bài Lab 2 — Practice 2: Pre-trained Neural Network Architectures](./problem.jpg)

---

## Bản nộp chính thức & Cấu trúc thư mục (`v2`)

- **Bản chính chốt:** [`lab2_e2e_v2.ipynb`](./lab2_e2e_v2.ipynb) (`ResNet18 layer4 + HFlip` → **`93.46%` test accuracy**, `DenseNet121 Freeze` `90.48%` val, `ResNet18 Freeze` `87.88%` val, `VGG16 Freeze` `85.56%` val).
- **EDA tương tác:** [`eda_visual_v2.html`](./eda_visual_v2.html) (sinh bởi [`scripts/build_eda_html_v2.py`](./scripts/build_eda_html_v2.py)).
- **Báo cáo & theo dõi nhóm:** [`brief_report.md`](./brief_report.md), [`worklog.md`](./worklog.md), [`review.md`](./review.md), và tài liệu chi tiết trong [`docs/`](./docs/) (`task.md`, `lab2-flow-plan.md`, `tu-van-dap-lab2.md`, `t6_report.md`).
- **Minh chứng 7 thành viên:** [`submissions/`](./submissions/) (`T1–T7`) và [`outputs/members/`](./outputs/members/).
- **Kết quả bản chính:** [`outputs/full/`](./outputs/full/) (`curves.png`, `val_confusion.png`, `test_confusion.png`, `val_gradcam.png`, `val_worst_errors.png`, `demo.png`, `results.json`).
- **Xem TensorBoard (local):** `uv run tensorboard --logdir=Lab/lab2/runs/full` (`runs/` được `.gitignore` chặn khỏi Git).

---

## 1. Hiểu nhanh: Lab 2 thực chất là làm gì?

Nếu **Lab 1** là *tự xây một mạng MLP đơn giản từ đầu* để phân loại ảnh xám FashionMNIST (`1 × 28 × 28`), thì **Lab 2** là học cách **đứng trên vai người khổng lồ (Transfer Learning)**:

1. **Lấy mạng CNN lớn đã huấn luyện sẵn trên ImageNet** từ `torchvision.models` (như `ResNet`, `VGG`, `DenseNet`, `MobileNetV2`, ...).
2. **Thay đầu ra (classification head)** cho khớp với số lớp của bài toán mới (ví dụ **CIFAR-10**: ảnh màu `3 × 32 × 32`, **10 lớp**).
3. **Chọn cách huấn luyện lại**: chỉ train lớp cuối (**Feature Extraction / Freeze**), mở khóa thêm vài tầng cuối (**Fine-tuning**), hoặc train toàn bộ mạng.
4. **Thử nghiệm nhiều kiến trúc & siêu tham số**, sau đó **dùng TensorBoard** để theo dõi và so sánh `Loss`, `Accuracy` trực quan thay vì chỉ đọc số trong terminal.

```mermaid
flowchart LR
    A["Tải model Pre-trained (ImageNet)"] --> B["Khám phá kiến trúc & đếm tham số"]
    B --> C["Freeze / Unfreeze & thay tầng cuối"]
    C --> D["Chuẩn bị dữ liệu (Resize + Normalize)"]
    D --> E["Train + ghi log TensorBoard (runs/)"]
    E --> F["Đánh giá Test & so sánh mô hình"]
```

---

## 2. Yêu cầu gốc của đề bài (Slide trang 23)

### 3 bài tập bắt buộc (*Exercises*)
1. **Thử nghiệm nhiều mô hình Pre-trained khác nhau**: Ví dụ `VGG` (`vgg16`), `DenseNet` (`densenet121`), `ResNet` (`resnet18`, `resnet50`), ...
2. **Điều chỉnh siêu tham số (*Hyperparameters*)**: `learning_rate`, `batch_size`, chiến lược đóng băng/mở khóa tầng, optimizer, regularization (`Dropout`, `weight_decay` — xem thêm trang 22).
3. **Theo dõi huấn luyện bằng TensorBoard**: Ghi lại các chỉ số (`Loss`, `Accuracy`, có thể thêm ảnh mẫu hoặc đồ thị kiến trúc) vào `Lab/lab2/runs/`.

### 7 bước tự cài đặt (*Steps*)
- [x] **Step 1 — Environment Setup**: Xác nhận đã cài `torch`, `torchvision`, `tensorboard` (đều đã có sẵn trong `pyproject.toml`, chạy `uv sync` nếu chưa cài). Khởi tạo `SummaryWriter` trỏ vào `Lab/lab2/runs/<ten-thi-nghiem>`.
- [x] **Step 2 — Load a Pre-trained Model**: Tải kiến trúc kèm trọng số ImageNet từ `torchvision.models` (dùng tham số `weights=...` chuẩn PyTorch mới thay cho `pretrained=True`).
- [x] **Step 3 — Explore the Model Architecture**: In kiến trúc mô hình để nhận diện tên các block, tầng phân loại cuối cùng, tổng số tham số và số tham số có thể huấn luyện (`requires_grad=True`).
- [x] **Step 4 — Adapt the Model for a Specific Task**:
  - Thay tầng phân loại cuối sao cho `out_features` bằng số lớp của dataset (CIFAR-10 → `10`).
  - Chọn chiến lược **Freeze** (đóng băng các tầng trích xuất đặc trưng phía trước) hoặc **Fine-tune** (mở khóa một số khối cuối).
- [x] **Step 5 — Prepare the Data**: Tải dataset (gợi ý chuẩn theo slide trang 24: **CIFAR-10**), áp dụng `torchvision.transforms` (resize phù hợp, chuyển Tensor, normalize đúng chuẩn) và tạo `DataLoader` cho `train` và `test`.
- [x] **Step 6 — Train the Model**: Thiết lập `device` (GPU/MPS/CPU), loss (`CrossEntropyLoss`), optimizer (chỉ truyền các tham số đang `requires_grad=True`), chạy vòng lặp huấn luyện và ghi log lên TensorBoard (`add_scalar`).
- [x] **Step 7 — Evaluate the Model**: Đánh giá `Test Loss`, `Test Accuracy (%)`, thời gian huấn luyện (`model.eval()` + `torch.no_grad()`) và so sánh công bằng giữa các mô hình / cấu hình.

---

## 3. Phân biệt 2 chiến lược cốt lõi (Trang 21 & 23)

| Chiến lược | Cách làm | Tham số cập nhật | Khi nào phù hợp | Tốc độ & Rủi ro |
| :--- | :--- | :--- | :--- | :--- |
| **Feature Extraction (Freeze)** | Đặt `requires_grad = False` toàn bộ backbone, chỉ thay và train lớp phân loại cuối | Rất ít (chỉ tầng cuối) | Dataset nhỏ, máy yếu/CPU, cần train nhanh làm baseline | Rất nhanh, ít overfitting nhưng trần accuracy có thể thấp hơn |
| **Fine-tuning (Unfreeze một phần)** | Giữ đóng băng các tầng đầu (học đặc trưng cơ bản như cạnh/màu), mở khóa 1–2 block cuối + lớp phân loại cuối | Vừa phải | Dataset vừa/khác biệt một phần so với ImageNet | Accuracy thường cao hơn; cần `learning_rate` nhỏ để tránh phá hỏng trọng số cũ |
| **Full Fine-tuning (mở toàn bộ)** | Cho phép toàn bộ mạng cập nhật trọng số với `lr` nhỏ | Toàn bộ mạng | Dataset lớn, có GPU (Colab/CUDA) | Tốn tài nguyên & thời gian nhất, dễ overfitting nếu không có regularization |

---

## 4. Tầng phân loại cuối của các kiến trúc phổ biến

Khi thay lớp đầu ra cho `num_classes`, mỗi họ mô hình đặt tên tầng khác nhau — cần kiểm tra kỹ ở **Step 3**:

| Kiến trúc (`torchvision.models`) | Tên tham số weights chuẩn | Tầng phân loại cuối cần thay |
| :--- | :--- | :--- |
| `resnet18` / `resnet50` | `ResNet18_Weights.DEFAULT` / `ResNet50_Weights.DEFAULT` | `model.fc` |
| `vgg16` | `VGG16_Weights.DEFAULT` | `model.classifier[6]` |
| `densenet121` | `DenseNet121_Weights.DEFAULT` | `model.classifier` |
| `mobilenet_v2` | `MobileNet_V2_Weights.DEFAULT` | `model.classifier[1]` |

---

## 5. Các điểm bẫy cần lưu ý khi đọc Slide ví dụ (Trang 24)

Ví dụ mẫu ở trang 24 chỉ là khung minh họa ngắn — khi làm thật cần tránh các lỗi/thiếu sót sau:

1. **`pretrained=True` đã cũ (deprecated)**: PyTorch mới khuyến nghị truyền `weights=...` (vd: `ResNet18_Weights.DEFAULT`), đồng thời mỗi bộ weights có thể tra cứu sẵn transform chuẩn qua `.transforms()`.
2. **Chưa đóng băng backbone khi chỉ tối ưu tầng cuối**: Ví dụ slide truyền `resnet18.fc.parameters()` vào optimizer nhưng không đặt `requires_grad = False` cho các tầng khác, khiến PyTorch vẫn tính gradient thừa → tốn RAM và chậm hơn.
3. **Kích thước ảnh & Normalization trên CIFAR-10**:
   - Ảnh gốc CIFAR-10 chỉ `32 × 32`, rất nhỏ so với ảnh ImageNet `224 × 224`. Nếu không resize, feature map đi qua các tầng tích chập/pooling sẽ co rất nhanh.
   - Tuy nhiên, nếu chạy **CPU** thì resize lên `224 × 224` (nhất là với `VGG16`) sẽ **rất chậm** — cả nhóm nên thống nhất kích thước ảnh/môi trường (vd: Google Colab GPU) hoặc dùng cùng một `subset`/kích thước khi so sánh.
   - Nên dùng mean/std chuẩn ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) thay vì `(0.5, 0.5, 0.5)` khi tận dụng trọng số ImageNet.
4. **Slide ví dụ thiếu các phần bắt buộc của Practice 2**: Ví dụ chỉ train 2 epochs với `batch_size=4`, không đẩy dữ liệu/mô hình lên `device` (GPU), **không có vòng đánh giá tập `test`** và **không có `SummaryWriter` của TensorBoard**.
5. **Chỉ giữ tham số `requires_grad=True` cho optimizer**: Luôn lọc các tham số đang mở khóa trước khi truyền vào `SGD` / `Adam` / `AdamW`.
6. **Chế độ `train()` / `eval()` ảnh hưởng mạnh hơn Lab 1**: Các mạng như `ResNet`, `DenseNet`, `VGG` có `BatchNorm` và/hoặc `Dropout`, nên bắt buộc gọi `model.train()` khi huấn luyện và `model.eval()` + `torch.no_grad()` khi đánh giá.

---

## 6. Mở TensorBoard để quan sát quá trình huấn luyện

Từ thư mục gốc dự án (sau khi đã ghi log vào `Lab/lab2/runs/`):

```bash
uv run tensorboard --logdir=Lab/lab2/runs
```

Gợi ý đặt tên thư mục log riêng cho mỗi lần chạy (vd: `runs/resnet18_freeze_lr1e-3`, `runs/densenet121_finetune_lr1e-4`) để TensorBoard tự chồng nhiều đường lên cùng biểu đồ so sánh.

---

## 7. Lưu ý trước khi chia task Lab 2 (rút kinh nghiệm từ Lab 1)

Khi lập `Lab/lab2/task.md` cho 7 thành viên, nên chốt trước 5 quy tắc nhỏ để tránh lặp lại rắc rối của Lab 1:

1. **Khóa chung bài toán & cấu hình mốc**: cùng dataset (**CIFAR-10**), cùng kích thước ảnh, cùng `seed`, cùng số `epochs` và cùng cách tính metric để so sánh công bằng giữa các mô hình.
2. **Mỗi thành viên tạo 1 file code/notebook riêng** (vd: `t2_<username>.ipynb`) thay vì cả 7 người sửa chung 1 file → **hết conflict JSON khi merge**.
3. **Thống nhất tiền tố nhánh viết thường** `lab2/<mã-task>-<chủ-đề>-<username>` (không lẫn `Lab2/` và `lab2/`).
4. **Không push thẳng lên `main`**: tất cả gửi PR để lead review.
5. **Không commit file nặng lên Git**: tránh commit checkpoint `.pth`/`.pt` và thư mục dữ liệu `CIFAR-10`; với log TensorBoard (`runs/`), thống nhất commit ảnh chụp màn hình vào `outputs/` hoặc chỉ giữ log nhẹ cần thiết.

---

## 8. Tài liệu tham khảo chính thức

- [Torchvision Models and Pre-trained Weights](https://pytorch.org/vision/stable/models.html)
- [Transfer Learning for Computer Vision Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Visualizing Models, Data, and Training with TensorBoard](https://pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)
