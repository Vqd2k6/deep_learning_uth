# 🚀 CourseWork — Đề Tài 09: ViT Image Classification

> **Lớp học phần**: `[HKI2627] - [012012710504] - Học sâu - CNS_CS1`  
> **GVHD**: TS. Nguyễn Thị Khánh Tiên  
> **Nhóm thực hiện**: Nhóm 09 — UTH (Trường Đại học Giao thông Vận tải TP.HCM)

---

## 📌 Thông tin đề tài (Topic Specification)

| Hạng mục | Nội dung chi tiết |
| :--- | :--- |
| **Mã đề tài** | **09** |
| **Nhóm bài toán (Category)** | Classification (Phân loại ảnh) |
| **Chủ đề (Topic)** | **ViT Image Classification** |
| **Mục tiêu (Goal)** | Phân loại hình ảnh sử dụng kiến trúc **Vision Transformer (ViT)** |
| **Tập dữ liệu (Dataset)** | **Tiny ImageNet** ([Kaggle Link](https://www.kaggle.com/c/tiny-imagenet)) hoặc **CIFAR-100** |
| **Kiến trúc mô hình (Model)** | **ViT** (*Patch Embedding* + *Positional Encoding* + *Transformer Encoder*) |
| **Mở rộng (Extension)** | 1. So sánh **ViT vs. CNN** với **cùng số lượng tham số** (*same parameter count*)<br>2. **Trực quan hóa cơ chế chú ý** (*Visualize Self-Attention / Attention Rollout*) |

---

## 📂 Cấu trúc thư mục `CourseWork/`

```text
CourseWork/
├── configs/                # File cấu hình siêu tham số cho ViT và CNN đối chứng
│   └── experiment.yaml
├── data/                   # Script tải và chuẩn bị dữ liệu Tiny ImageNet / CIFAR-100
├── notebooks/              # Jupyter Notebooks khám phá dữ liệu (EDA), huấn luyện & demo
├── src/                    # Mã nguồn chính của đồ án
│   ├── __init__.py
│   ├── models/             # Cài đặt kiến trúc ViT (Patch Embedding + Transformer) & CNN tương đương tham số
│   │   └── __init__.py
│   └── utils/              # Vòng lặp train/eval, đếm tham số, trực quan hóa Attention Map
│       └── __init__.py
├── outputs/
│   ├── checkpoints/        # Lưu trọng số mô hình tốt nhất (.pth)
│   └── attention_maps/     # Hình ảnh trực quan hóa Attention Rollout trên ảnh test
└── report/                 # Báo cáo kỹ thuật, bảng biểu so sánh ViT vs. CNN
```

---

## 🧠 Kế hoạch triển khai kỹ thuật

### 1. Xử lý dữ liệu (Dataset & Augmentation)
- **Tiny ImageNet**: 200 lớp, mỗi lớp 500 ảnh train, 50 ảnh val, kích thước `64 × 64`.
- **CIFAR-100** *(phương án thay thế/đối chứng nhanh)*: 100 lớp, 50,000 ảnh train, 10,000 ảnh test, kích thước `32 × 32`.
- **Data Augmentation cho ViT**: Do ViT ít *inductive bias* hơn CNN trên tập dữ liệu vừa và nhỏ, cần kết hợp Random Crop, Horizontal Flip, RandAugment / ColorJitter, Mixup / CutMix và Label Smoothing + AdamW + Cosine Annealing LR.

### 2. Kiến trúc Vision Transformer (ViT)
1. **Patch Embedding**: Chia ảnh $H \times W \times C$ thành chuỗi $N = \frac{H \cdot W}{P^2}$ các patch kích thước $P \times P$, chiếu tuyến tính sang chiều ẩn $D$.
2. **`[CLS]` Token & Positional Embedding**: Ghép thêm vector đại diện phân loại `[CLS]` và cộng ma trận vị trí khả học $\mathbf{E}_{pos} \in \mathbb{R}^{(N+1) \times D}$.
3. **Transformer Encoder ($L$ khối)**:
   - Pre-Norm (`LayerNorm`) -> **Multi-Head Self-Attention (MSA)** + Residual Connection.
   - Pre-Norm (`LayerNorm`) -> **MLP Block (GELU + Dropout)** + Residual Connection.
4. **Classification Head**: `LayerNorm` + `Linear(D, num_classes)` trên đầu ra của token `[CLS]`.

### 3. Thực nghiệm mở rộng (Extensions)
- **So sánh công bằng ViT vs. CNN (Same Parameter Count)**:
  - Thiết kế / chọn kiến trúc CNN (ví dụ biến thể ResNet / ConvNeXt-Tiny thu nhỏ) có tổng số tham số khả học ($\approx \text{Params}$) tương đương với mô hình ViT.
  - So sánh trên cùng điều kiện dữ liệu về: **Top-1 / Top-5 Accuracy**, **Tốc độ hội tụ theo Epoch**, **Thời gian huấn luyện / Thông lượng (imgs/sec)** và khả năng chống overfitting.
- **Visualize Attention**:
  - Trích xuất ma trận trọng số chú ý từ các tầng Multi-Head Self-Attention.
  - Cài đặt kỹ thuật **Attention Rollout** (nhân tích lũy ma trận attention có tính đến kết nối tắt residual) để phủ bản đồ nhiệt (*heatmap*) lên ảnh gốc, lý giải vùng vật thể mà ViT tập trung nhận diện.
