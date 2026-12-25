# 🧪 Lab 2 (Practice 2): Hands-on Practice with Pre-trained Neural Network Architectures

> **Nguồn đề bài**: `Slide/Chapter 3 - TRAINING DEEP NEURAL NETWORKS (1).pdf` — Trang 23

![Đề bài Lab 2 - Practice 2: Pre-trained Neural Network Architectures](./problem.jpg)

---

## 🎯 Mục tiêu học tập (Objective)
- Làm quen với việc tải và sử dụng các kiến trúc mạng nơ-ron đã được huấn luyện sẵn (*pre-trained models*) từ `torchvision.models`.
- Hiểu cách điều chỉnh (*adapt*), đóng băng tầng (*freeze layers* — Transfer Learning) và tinh chỉnh (*fine-tune*) các mô hình pre-trained cho bài toán phân loại cụ thể.
- Biết cách tích hợp **TensorBoard** để theo dõi trực quan quá trình huấn luyện.

---

## 🏋️ Yêu cầu bài tập (Exercises)
1. **Thử nghiệm nhiều mô hình Pre-trained khác nhau**: Ví dụ `VGG` (`vgg16`), `DenseNet` (`densenet121`), `ResNet` (`resnet18`, `resnet50`),...
2. **Tinh chỉnh siêu tham số (Hyperparameters)**: Thử nghiệm với `learning_rate`, `batch_size`, chiến lược đóng băng/mở khóa tầng, bộ tối ưu,...
3. **Giám sát bằng TensorBoard**: Ghi log `Loss`, `Accuracy` (và đồ thị mô hình/ảnh mẫu nếu muốn) vào thư mục `runs/`.

---

## 📋 Hướng dẫn tự code 7 bước (Steps)

- [ ] **Step 1: Thiết lập môi trường (Environment Setup)**
  - Đảm bảo đã cài đặt `torch`, `torchvision`, và `tensorboard`.
  - Khởi tạo `SummaryWriter` từ `torch.utils.tensorboard` trỏ vào `Lab/lab2/runs/<ten_thi_nghiem>`.
- [ ] **Step 2: Tải mô hình Pre-trained (Load a Pre-trained Model)**
  - Dùng `torchvision.models` để tải kiến trúc kèm trọng số huấn luyện sẵn trên ImageNet.
  - *Lưu ý PyTorch mới*: Thay vì `pretrained=True` (đã deprecated ở bản mới), tra cứu tham số `weights=...` (ví dụ `ResNet18_Weights.DEFAULT` hoặc `VGG16_Weights.DEFAULT`).
- [ ] **Step 3: Khám phá kiến trúc mô hình (Explore the Model Architecture)**
  - In cấu trúc mô hình (`print(model)`) để quan sát tên các khối và đặc biệt là **tầng phân loại cuối cùng** (ví dụ: ở ResNet là `model.fc`, ở VGG/DenseNet là `model.classifier`).
  - Đếm tổng số tham số (`numel()`) và số tham số đang cho phép huấn luyện (`requires_grad`).
- [ ] **Step 4: Điều chỉnh mô hình cho bài toán đích (Adapt the Model for a Specific Task)**
  - **Chiến lược 1 — Feature Extraction (Freeze earlier layers)**: Đặt `param.requires_grad = False` cho các tầng trích xuất đặc trưng phía trước.
  - **Chiến lược 2 — Fine-tuning**: Mở khóa (`requires_grad = True`) một vài khối cuối cùng với `learning_rate` nhỏ.
  - **Thay thế tầng phân loại cuối**: Đổi lớp `Linear` cuối cùng sao cho `out_features` khớp đúng với **số lượng lớp (classes)** của tập dữ liệu bạn chọn (ví dụ CIFAR-10 có 10 lớp).
- [ ] **Step 5: Chuẩn bị dữ liệu (Prepare the Data)**
  - Chọn tập dữ liệu thực hành (ví dụ `CIFAR-10` như ví dụ ở trang 24 của slide Chapter 3, hoặc tập ảnh phân loại tùy chọn).
  - Dùng `torchvision.transforms` để resize/crop kích thước ảnh phù hợp với đầu vào của mô hình ImageNet (thường là `224x224`) và chuẩn hóa theo mean/std của ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - Tạo `DataLoader` cho tập `train` và `test`/`val`.
- [ ] **Step 6: Huấn luyện mô hình & Ghi log TensorBoard (Train the Model)**
  - Định nghĩa hàm mất mát và optimizer (chú ý chỉ truyền các tham số có `requires_grad=True` vào optimizer nếu bạn freeze tầng).
  - Trong vòng lặp huấn luyện, dùng `writer.add_scalar("Loss/train", ...)` và `writer.add_scalar("Accuracy/train", ...)` để theo dõi trên TensorBoard.
- [ ] **Step 7: Đánh giá mô hình (Evaluate the Model)**
  - Đánh giá độ chính xác trên tập `test` và so sánh hiệu năng giữa các kiến trúc (ví dụ VGG vs. DenseNet vs. ResNet) cũng như các cấu hình hyperparameter.

---

## 📈 Cách mở TensorBoard để quan sát
Chạy lệnh sau tại thư mục `Lab/lab2`:
```bash
uv run tensorboard --logdir=runs
```

## 📚 Tài liệu tham khảo chính thức
- [Torchvision Models and Pre-trained Weights](https://pytorch.org/vision/stable/models.html)
- [Transfer Learning for Computer Vision Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Visualizing Models, Data, and Training with TensorBoard](https://pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)
