<div align="center">

# 🧠 HỌC SÂU — DEEP LEARNING
### `[HKI2627] - [012012710504] - Học sâu - CNS_CS1`

**Trường Đại học Giao thông Vận tải TP.HCM (UTH)**  
*University of Transport Ho Chi Minh City*

[![University](https://img.shields.io/badge/UTH-TP.HCM-005BAC?style=for-the-badge)](https://ut.edu.vn/)
[![Course](https://img.shields.io/badge/Course-012012710504-0A7E8C?style=for-the-badge)](#)
[![Group](https://img.shields.io/badge/Nh%C3%B3m-09-FF6B35?style=for-the-badge)](#-thành-viên-nhóm-09)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)

---

**Giảng viên hướng dẫn (GVHD):** TS. Nguyễn Thị Khánh Tiên  
**Học kỳ:** Học kỳ I — Năm học 2026–2027 (`HKI2627`) | **Lớp:** `CNS_CS1` | **Nhóm:** `Nhóm 09`

[Giới thiệu môn học](#-giới-thiệu-môn-học-học-sâu) •
[Thành viên nhóm](#-thành-viên-nhóm-09) •
[Cấu trúc thư mục](#-cấu-trúc-thư-mục-dự-án) •
[Thực hành (Lab)](#-bài-thực-hành-lab) •
[Đồ án (CourseWork)](#-đồ-án-môn-học-coursework--đề-tài-09) •
[Thuyết trình](#-thuyết-trình-presentation--vision-transformer)

</div>

---

## 📋 Thông tin chung

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Trường** | **UTH** — Trường Đại học Giao thông Vận tải TP.HCM |
| **Tên học phần** | Học sâu (*Deep Learning*) |
| **Mã lớp học phần** | `[HKI2627] - [012012710504] - Học sâu - CNS_CS1` |
| **Giảng viên hướng dẫn** | **TS. Nguyễn Thị Khánh Tiên** |
| **Nhóm thực hiện** | **Nhóm 09** (07 thành viên) |
| **Chủ đề Đồ án & Seminar** | **Vision Transformer (ViT) for Image Classification** |

---

## 👥 Thành viên Nhóm 09

> *Cập nhật họ tên, MSSV và phân công nhiệm vụ cụ thể của 7 thành viên trong bảng dưới đây:*

| STT | Họ và Tên | MSSV | Vai trò | Phụ trách chính |
| :-: | :--- | :---: | :---: | :--- |
| **01** | *(Điền tên thành viên 1)* | *(Điền MSSV)* | Nhóm trưởng | Điều phối chung, Kiến trúc ViT & Thực hành Lab |
| **02** | *(Điền tên thành viên 2)* | *(Điền MSSV)* | Thành viên | Tiền xử lý dữ liệu Tiny ImageNet / CIFAR-100 & Augmentation |
| **03** | *(Điền tên thành viên 3)* | *(Điền MSSV)* | Thành viên | Cài đặt Patch Embedding & Transformer Encoder |
| **04** | *(Điền tên thành viên 4)* | *(Điền MSSV)* | Thành viên | Xây dựng mô hình CNN đối chứng (cùng số lượng tham số) |
| **05** | *(Điền tên thành viên 5)* | *(Điền MSSV)* | Thành viên | Huấn luyện, Tinh chỉnh Hyperparameters & Đánh giá |
| **06** | *Nguyễn Khánh Hiền* | *056306006423* | Thành viên | Trực quan hóa Self-Attention (Attention Rollout) |
| **07** | *(Điền tên thành viên 7)* | *(Điền MSSV)* | Thành viên | Tổng hợp Báo cáo kỹ thuật & Thiết kế Slide Thuyết trình |

---

## 📖 Giới thiệu môn học Học sâu

Học phần **Học sâu (Deep Learning)** trang bị nền tảng lý thuyết toán học lẫn kỹ năng thực chiến xây dựng, huấn luyện, tinh chỉnh và đánh giá các kiến trúc mạng nơ-ron sâu hiện đại trong **Thị giác máy tính (Computer Vision)** và **Xử lý ngôn ngữ tự nhiên (NLP)**. Nội dung môn học trải dài qua các trụ cột chính:

1. **Tổng quan về Học sâu & Xử lý dữ liệu (Introduction & Data Visualization)**
   - Sự phát triển từ Trí tuệ nhân tạo (AI), Học máy truyền thống (Machine Learning) đến Học sâu (Deep Learning).
   - Xử lý, chuẩn hóa, trực quan hóa dữ liệu với hệ sinh thái Python và tính toán Tensor tăng tốc bằng GPU trên **PyTorch**.
2. **Mạng Nơ-ron Nhân tạo (Artificial Neural Networks — ANN / MLP)**
   - Mô hình nơ-ron sinh học đến Perceptron đa tầng, các hàm kích hoạt (*ReLU, GELU, Sigmoid, Softmax*) và hàm mất mát (*Cross-Entropy, MSE*).
   - Cơ chế lan truyền tiến (*Forward Propagation*), đạo hàm tự động (*Autograd*) và giải thuật lan truyền ngược (*Backpropagation*).
3. **Huấn luyện & Tối ưu hóa Mạng Nơ-ron sâu (Training Deep Neural Networks)**
   - Các chiến lược tối ưu hóa (*SGD, Momentum, Adam, AdamW*), điều chỉnh tốc độ học (*Learning Rate Schedulers*) và *Batch Normalization*.
   - Kỹ thuật chống quá khớp (*Overfitting*) và ổn định gradient: *Dropout, L1/L2 Regularization (Weight Decay), Early Stopping, Gradient Clipping* và giám sát huấn luyện qua **TensorBoard**.
4. **Học chuyển giao & Tinh chỉnh mô hình (Transfer Learning & Fine-tuning)**
   - Tái sử dụng đặc trưng (*Feature Extraction*) và tinh chỉnh (*Fine-tuning*) các mạng Pre-trained quy mô lớn từ `torchvision.models`.
   - Làm chủ hệ sinh thái **Hugging Face** (`transformers`, `datasets`, `evaluate`, `Trainer`) cho các tác vụ phân tích và phân loại văn bản.
5. **Mạng Nơ-ron Tích chập & Thị giác máy tính (CNNs & Object Detection)**
   - Phép tích chập (*Convolution*), *Padding, Stride, Pooling* và sự tiến hóa của các kiến trúc kinh điển (*LeNet, AlexNet, VGG, ResNet, DenseNet*).
   - Tổng quan các phương pháp phát hiện đối tượng (*Object Detection Survey*: họ mô hình 2 giai đoạn R-CNN và 1 giai đoạn YOLO/SSD).
6. **Mạng Nơ-ron Hồi quy & Kiến trúc Transformer / ViT (RNNs & Vision Transformers)**
   - Xử lý dữ liệu chuỗi với *RNN, LSTM, GRU* và vấn đề triệt tiêu/bùng nổ đạo hàm.
   - Cơ chế **Self-Attention** và bước ngoặt đưa kiến trúc **Vision Transformer (ViT)** vào bài toán nhận dạng ảnh, mở ra sự đối sánh trực tiếp giữa *Transformer* và *CNN*.

---

## 🗂️ Cấu trúc thư mục dự án

```text
deep_learning_uth/
├── README.md                   # Tài liệu tổng quan kho lưu trữ Nhóm 09
├── pyproject.toml              # Cấu hình dự án & quản lý thư viện bằng uv
├── .python-version             # Cố định phiên bản Python 3.12 tương thích PyTorch/CUDA
├── .gitignore                  # Loại trừ dữ liệu nặng, checkpoints, logs tạm
│
├── Lab/                        # 🧪 Bài tập thực hành cá nhân (tự code tay theo hướng dẫn)
│   ├── README.md
│   ├── lab1/                   # Practice 1: PyTorch FashionMNIST Classification
│   ├── lab2/                   # Practice 2: Pre-trained Architectures (VGG, DenseNet,...) & TensorBoard
│   └── lab3/                   # Practice 3: Hugging Face (Sentiment Analysis & Binary Text Fine-tuning)
│
├── CourseWork/                 # 🚀 Đồ án môn học — Đề tài 09: ViT Image Classification
│   ├── README.md               # Đặc tả đề tài, kiến trúc & kế hoạch thực nghiệm
│   ├── configs/                # Cấu hình siêu tham số (experiment.yaml)
│   ├── data/                   # Dữ liệu Tiny ImageNet / CIFAR-100
│   ├── notebooks/              # Jupyter Notebooks thử nghiệm & phân tích
│   ├── src/                    # Mã nguồn mô hình ViT, CNN đối chứng & Attention Rollout
│   ├── outputs/                # Checkpoints trọng số & hình ảnh bản đồ nhiệt Attention
│   └── report/                 # Báo cáo tổng kết đồ án
│
├── Presentation/               # 🎤 Chuyên đề thuyết trình — Vision Transformer (ViT)
│   ├── README.md               # Đề cương thuyết trình chia cho 7 thành viên & tài liệu gốc
│   ├── slides/                 # Slide thuyết trình chính thức
│   ├── figures/                # Sơ đồ minh họa kiến trúc & biểu đồ thực nghiệm
│   └── references/             # Các bài báo khoa học tham khảo (ICLR, NeurIPS,...)
│
└── Slide/                      # 📚 Slide bài giảng tham khảo của môn học (Chapters 1–6)
```

---

## 🧪 Bài thực hành (`Lab/`)

> Toàn bộ bài tập trong [`Lab/`](./Lab/) được thiết kế để **tự tay cài đặt code** dựa trên lộ trình từng bước và tài liệu chính thức của PyTorch / Hugging Face.

| Bài Lab | Chủ đề thực hành | Nội dung trọng tâm | Chi tiết |
| :---: | :--- | :--- | :---: |
| **Lab 1** | **PyTorch FashionMNIST Classification** | Tensors, Datasets/DataLoaders, Transforms, xây dựng `nn.Module`, vòng lặp huấn luyện, lưu/nạp model, vẽ biểu đồ Loss & đối chiếu ảnh dự đoán. | [`Lab/lab1/`](./Lab/lab1/) |
| **Lab 2** | **Pre-trained Neural Network Architectures** | Thử nghiệm `torchvision.models` (VGG, DenseNet, ResNet,...), đóng băng/mở khóa tầng (*Transfer Learning*), thay tầng phân loại cuối & theo dõi bằng **TensorBoard**. | [`Lab/lab2/`](./Lab/lab2/) |
| **Lab 3** | **Get Started with Hugging Face** | **Ex 1**: Phân tích cảm xúc với Pre-trained Hub model & Tokenizer.<br>**Ex 2**: Fine-tune mô hình phân loại văn bản nhị phân với `datasets`, `evaluate` & `Trainer`. | [`Lab/lab3/`](./Lab/lab3/) |

---

## 🚀 Đồ án môn học (`CourseWork/`) — Đề tài 09

Chi tiết đặc tả và kiến trúc xem tại [`CourseWork/README.md`](./CourseWork/README.md).

- **Chủ đề**: **ViT Image Classification** (Mã đề tài: **09** — Nhóm bài toán: *Classification*)
- **Mục tiêu**: Xây dựng và huấn luyện mô hình **Vision Transformer (ViT)** để phân loại ảnh đa lớp.
- **Tập dữ liệu**: [**Tiny ImageNet**](https://www.kaggle.com/c/tiny-imagenet) (200 lớp, ảnh `64×64`) hoặc **CIFAR-100** (100 lớp, ảnh `32×32`).
- **Kiến trúc cốt lõi**: `Patch Embedding` + `[CLS] Token & Positional Encoding` + `Transformer Encoder` + `MLP Classification Head`.
- **Mở rộng nghiên cứu (Extensions)**:
  1. **So sánh ViT vs. CNN**: Đối chiếu công bằng với kiến trúc CNN có **cùng số lượng tham số** (*same parameter count*) về độ chính xác, tốc độ hội tụ và khả năng tổng quát hóa.
  2. **Trực quan hóa Attention**: Giải thích quyết định của mô hình thông qua bản đồ nhiệt *Self-Attention / Attention Rollout*.

---

## 🎤 Thuyết trình (`Presentation/`) — Vision Transformer

Chi tiết đề cương 7 phần và danh mục bài báo gốc xem tại [`Presentation/README.md`](./Presentation/README.md).

- Phân tích sâu bài báo nền tảng *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"* (Dosovitskiy et al., ICLR 2021).
- Trình bày trực quan luồng biến đổi từ bức ảnh 2D sang chuỗi token, cơ chế *Multi-Head Self-Attention*, sự khác biệt về *Inductive Bias* giữa ViT và CNN, cùng kết quả thực nghiệm của Nhóm 09.

---

## ⚙️ Hướng dẫn cài đặt môi trường (với `uv`)

Dự án sử dụng [**`uv`**](https://docs.astral.sh/uv/) để quản lý môi trường ảo và thư viện cực nhanh (đã ghim sẵn Python `3.12` trong `.python-version` để tương thích ổn định với PyTorch & GPU CUDA):

```bash
uv sync
uv run jupyter lab Lab/lab1/fashion_mnist.ipynb
uv add <ten-thu-vien>
uv run tensorboard --logdir=Lab/lab2/runs
```

---

<div align="center">

**© 2026–2027 Nhóm 09 — Lớp `[HKI2627] - [012012710504] - Học sâu - CNS_CS1`**  
*Trường Đại học Giao thông Vận tải TP.HCM (UTH) • GVHD: TS. Nguyễn Thị Khánh Tiên*

</div>
