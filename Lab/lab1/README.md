# 🧪 Lab 1 (Practice 1): PyTorch FashionMNIST Classification

> **Nguồn đề bài**: `Slide/Chapter 2 - ARTIFICIAL NEURAL NETWORKS.pdf` — Trang 19

---

## 🎯 Mục tiêu học tập (Learn)
Trước khi bắt tay vào code, hãy ôn lại các khái niệm cốt lõi trong PyTorch:
1. **Tensors**: Cấu trúc dữ liệu đa chiều và tính toán trên CPU/GPU (`device`).
2. **Datasets & DataLoaders**: Cách tải dữ liệu chuẩn có sẵn từ `torchvision.datasets` và chia batch bằng `torch.utils.data.DataLoader`.
3. **Transforms**: Tiền xử lý ảnh (chuyển ảnh PIL sang Tensor, chuẩn hóa giá trị pixel với `torchvision.transforms`).
4. **Model Building**: Kế thừa lớp `torch.nn.Module`, định nghĩa các tầng (`nn.Flatten`, `nn.Linear`, hàm kích hoạt `nn.ReLU`,...).
5. **Autograd & Optimization**: Cơ chế tính đạo hàm tự động (`loss.backward()`) và cập nhật trọng số với `torch.optim` (SGD, Adam,...).
6. **Model Saving / Loading**: Lưu và nạp lại `state_dict` của mô hình.

---

## 📋 Lộ trình tự code từng bước (Implement)

- [ ] **Bước 1: Chuẩn bị môi trường & Thiết lập `device`**
  - Kiểm tra xem máy có hỗ trợ CUDA (`torch.cuda.is_available()`) hay dùng CPU.
- [ ] **Bước 2: Định nghĩa Transforms & Tải tập dữ liệu FashionMNIST**
  - Sử dụng `torchvision.transforms` để chuyển dữ liệu về Tensor (và normalize nếu cần).
  - Tải tập `train` và tập `test` từ `torchvision.datasets.FashionMNIST`.
  - Bọc dữ liệu vào `DataLoader` với `batch_size` và `shuffle` phù hợp.
- [ ] **Bước 3: Xây dựng mạng Neural Network**
  - Tạo class kế thừa `nn.Module` (ảnh FashionMNIST có kích thước `1 x 28 x 28`, gồm `10` lớp quần áo/phụ kiện).
  - Viết hàm `__init__` và `forward(self, x)`.
- [ ] **Bước 4: Thiết lập Hàm mất mát (Loss) & Thuật toán tối ưu (Optimizer)**
  - Bài toán phân loại đa lớp (10 classes) -> gợi ý tìm hiểu `nn.CrossEntropyLoss`.
  - Chọn optimizer trong `torch.optim` (ví dụ `SGD` hoặc `Adam`).
- [ ] **Bước 5: Viết vòng lặp huấn luyện (Training Loop)**
  - Trong mỗi epoch và mỗi batch:
    1. Đưa dữ liệu `X, y` lên `device`.
    2. Xóa gradient cũ (`zero_grad`).
    3. Lan truyền tiến (*Forward pass*) để lấy dự đoán.
    4. Tính giá trị hàm mất mát (*Compute loss*).
    5. Lan truyền ngược (*Backward pass*).
    6. Cập nhật trọng số (*Optimizer step*).
  - Ghi nhận lại lịch sử `train_loss` (và `val_loss`) qua từng epoch để vẽ biểu đồ.
- [ ] **Bước 6: Đánh giá độ chính xác (Evaluate Model Accuracy)**
  - Chuyển mô hình sang chế độ đánh giá (`model.eval()`) và tắt tính gradient (`torch.no_grad()`).
  - Tính tổng số mẫu dự đoán đúng trên tập test để ra `Accuracy (%)` và `Average Test Loss`.
- [ ] **Bước 7: Lưu và tải lại mô hình (Save & Load Model)**
  - Lưu trọng số bằng `torch.save(model.state_dict(), ...)` vào thư mục `outputs/`.
  - Khởi tạo lại một instance mới của model và dùng `load_state_dict` để kiểm tra dự đoán.

---

## 🔬 Nhiệm vụ mở rộng & Trực quan hóa (Tasks)
- [ ] **Thử nghiệm siêu tham số (Hyperparameters)**: Thay đổi số tầng ẩn, số neuron, `learning_rate`, `batch_size`, số `epochs`, hoặc đổi giữa `SGD` và `Adam` rồi so sánh kết quả.
- [ ] **Trực quan hóa Loss**: Dùng `matplotlib.pyplot` vẽ đường cong Loss theo Epoch và lưu ảnh vào `outputs/`.
- [ ] **Hiển thị ảnh Dự đoán vs Thực tế**: Lấy một batch ảnh từ tập test, vẽ lưới ảnh kèm nhãn dự đoán (`Predicted`) và nhãn thật (`Actual`) với tên lớp (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).

---

## 📦 Sản phẩm cần nộp (Deliverables)
1. Jupyter Notebook tự cài đặt (`fashion_mnist.ipynb`).
2. Báo cáo ngắn gọn (Brief report) nhận xét quá trình thử nghiệm hyperparameters.
3. Biểu đồ Loss (`outputs/loss_curve.png`).
4. Hình ảnh so sánh nhãn dự đoán và thực tế (`outputs/predictions_vs_actual.png`).

Giải thích dễ hiểu cho phần Learning Rate và Scheduler (T3): [`T3_LR_Scheduler_Guide.md`](./T3_LR_Scheduler_Guide.md).

## 📚 Tài liệu tham khảo chính thức
- [PyTorch Quickstart Tutorial (FashionMNIST)](https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)
- [PyTorch Build the Neural Network](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
- [PyTorch Save and Load the Model](https://pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)
