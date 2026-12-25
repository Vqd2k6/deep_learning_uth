# Hướng dẫn dễ hiểu: Learning Rate và LR Scheduler (T3)

Tài liệu này giải thích notebook [`fashion_mnist.ipynb`](./fashion_mnist.ipynb), tập trung vào nhiệm vụ T3: so sánh learning rate và thử learning rate scheduler trên FashionMNIST.

## 1. Mục tiêu của thí nghiệm

Learning rate (LR) quyết định độ lớn mỗi bước cập nhật trọng số của mô hình:

- LR quá nhỏ: mỗi bước cập nhật rất ngắn, nên mô hình có thể học chậm.
- LR phù hợp: loss thường giảm ổn định và mô hình học được các đặc trưng hữu ích.
- LR quá lớn: các bước cập nhật có thể vượt qua vùng tốt; loss có thể dao động hoặc tăng mạnh. LR lớn không phải lúc nào cũng gây phân kỳ, vì kết quả còn phụ thuộc vào mô hình và dữ liệu.
- Scheduler thay đổi LR trong quá trình huấn luyện. Trong thí nghiệm này, `StepLR` giảm LR sau một số epoch nhất định.

Để so sánh công bằng, các lượt T3 dùng cùng kiến trúc, dữ liệu, batch size, số epoch, seed, optimizer SGD và momentum bằng 0. Chỉ LR hoặc việc bật scheduler thay đổi.

## 2. Chuẩn bị môi trường và dữ liệu

Notebook nhập PyTorch và các công cụ cần thiết:

- `torch` và `torch.nn` dùng để xây dựng và huấn luyện mạng.
- `DataLoader` chia dữ liệu thành các batch.
- `datasets` tải FashionMNIST; `transforms.ToTensor()` chuyển ảnh thành tensor.
- `time` đo thời gian huấn luyện.
- `matplotlib.pyplot` vẽ biểu đồ loss.
- `Path` tạo và lưu hình vào thư mục kết quả.

Seed `42` giúp khởi tạo ngẫu nhiên có thể lặp lại. `device` chọn CUDA nếu máy có GPU CUDA dùng được, nếu không thì chạy bằng CPU.

FashionMNIST có 60.000 ảnh huấn luyện và 10.000 ảnh kiểm tra. Mỗi ảnh xám có kích thước `1 × 28 × 28`. `batch_size=64`; dữ liệu train được xáo trộn còn dữ liệu test giữ thứ tự cố định.

## 3. Mô hình phân loại

Mạng MLP trong notebook xử lý mỗi ảnh theo chuỗi:

`1 × 28 × 28 → Flatten(784) → Linear(784, 256) → ReLU → Linear(256, 128) → ReLU → Linear(128, 10)`

`Flatten` trải ảnh thành vector 784 giá trị. Hai tầng ẩn học đặc trưng; `ReLU` tạo phi tuyến. Tầng cuối tạo 10 logits, mỗi giá trị ứng với một lớp quần áo/phụ kiện. Không thêm Softmax trước `CrossEntropyLoss`, vì hàm loss này nhận logits trực tiếp.

## 4. Loss, optimizer và huấn luyện

`CrossEntropyLoss` đo mức khác nhau giữa logits dự đoán và nhãn đúng. SGD tính toán cập nhật trọng số bằng gradient; LR điều khiển độ lớn cập nhật. Baseline dùng `lr=0.01`, `momentum=0`, `batch_size=64` và 10 epoch.

Trong mỗi batch, notebook:

1. Chuyển ảnh và nhãn đến thiết bị đang dùng.
2. Xóa gradient cũ bằng `optimizer.zero_grad()`.
3. Tính dự đoán bằng mô hình.
4. Tính loss, rồi gọi `loss.backward()` để tính gradient.
5. Gọi `optimizer.step()` để cập nhật trọng số.

Loss trung bình được tính theo số ảnh của toàn bộ tập train trong epoch đó. Lưu loss từng epoch giúp quan sát tốc độ học và vẽ đường cong.

## 5. Đánh giá mô hình

`model.eval()` đặt mô hình ở chế độ đánh giá. `torch.no_grad()` tắt tính gradient vì khi kiểm tra không cập nhật trọng số.

- **Test Loss** là loss trung bình trên 10.000 ảnh test.
- **Test Accuracy** là phần trăm ảnh được phân loại đúng.
- Thời gian trong bảng là thời gian huấn luyện, không gồm phần đánh giá test.

## 6. Các lượt thử learning rate

Cell T3 cuối chạy các cấu hình sau, mỗi lượt khởi tạo model mới:

| Cấu hình | LR trong quá trình huấn luyện |
|---|---|
| LR nhỏ | `1e-4` trong cả 10 epoch |
| LR vừa | `1e-3` trong cả 10 epoch |
| Baseline LR | `0.01` trong cả 10 epoch |
| LR lớn | `1e-1` trong cả 10 epoch |
| Scheduler | `0.01` trong 5 epoch đầu, sau đó `0.001` trong 5 epoch cuối |

`torch.manual_seed(42)` được đặt lại trước mỗi model để khởi tạo trọng số giống nhau. Mỗi lượt tạo `DataLoader` với generator seed `42` để thứ tự batch cũng giống nhau. Nhờ vậy, khác biệt kết quả chủ yếu đến từ LR và scheduler.

`results` giữ loss theo từng epoch, loss cuối, test loss, accuracy, thời gian và lịch sử LR của từng cấu hình. Nếu chỉ chạy cell khởi tạo riêng lẻ ở phía trên, cell T3 cuối vẫn sẽ khởi tạo lại toàn bộ các cấu hình và kết quả có thể thay đổi so với lần chạy sơ bộ trước đó.

## 7. StepLR hoạt động ra sao?

Scheduler được tạo với `step_size=5` và `gamma=0.1`:

- `step_size=5`: giảm LR sau mỗi 5 epoch.
- `gamma=0.1`: nhân LR hiện tại với `0.1` mỗi lần giảm.
- LR bắt đầu là `0.01`; sau epoch thứ 5 sẽ thành `0.001`.

`scheduler.step()` được gọi sau khi hoàn thành các batch của mỗi epoch. Vì thế, epoch 1–5 dùng LR `0.01`, epoch 6–10 dùng LR `0.001`. Nhật ký LR trong kết quả xác nhận đúng lịch này.

## 8. Kết quả so sánh đã chạy

Các số dưới đây đến từ lượt chạy có seed và thứ tự batch được cố định trong cell T3 cuối:

| Cấu hình | Train Loss cuối | Test Loss cuối | Test Accuracy | Thời gian train |
|---|---:|---:|---:|---:|
| `lr=1e-4` | 2.2253 | 2.2204 | 35.18% | 81.91 giây |
| `lr=1e-3` | 0.8454 | 0.8408 | 67.91% | 80.73 giây |
| `lr=0.01` | 0.4266 | 0.4877 | 82.92% | 79.32 giây |
| `lr=0.1` | 0.2696 | 0.3693 | 86.59% | 80.80 giây |
| `lr=0.01 + StepLR` | 0.4663 | 0.4953 | 82.40% | 82.28 giây |

Trong các cấu hình đã thử, `1e-4` học chậm rõ rệt. `1e-1` cho accuracy cao nhất trong lượt chạy so sánh này và loss không phân kỳ. `StepLR` đã giảm LR đúng lịch, nhưng với 10 epoch và cấu hình hiện tại, kết quả test chưa tốt hơn LR cố định `0.01`. Kết quả này chỉ mô tả thí nghiệm cụ thể; không có nghĩa `StepLR` luôn kém hơn.

Các kết quả chạy sơ bộ trước đó có thể khác do DataLoader dùng trạng thái shuffle ngẫu nhiên khác. Khi báo cáo T3, hãy dùng nhất quán kết quả từ cell chạy toàn bộ cấu hình và biểu đồ được tạo cùng lượt.

## 9. Biểu đồ loss

Cell T3 vẽ **Train Loss theo epoch** cho bốn LR cố định và cấu hình StepLR. Trục ngang là epoch; trục dọc là train loss; chú giải cho biết cấu hình tương ứng. Biểu đồ được lưu tại [`outputs/t3_lr_loss.png`](./outputs/t3_lr_loss.png).

Biểu đồ giúp so sánh tốc độ giảm loss. Nó không thay thế Test Loss hoặc Accuracy: các metric test cần thiết để đánh giá khả năng dự đoán trên dữ liệu chưa dùng cập nhật trọng số.

## 10. Cách chạy lại

1. Chọn kernel `.venv` của dự án trong VS Code.
2. Chạy notebook theo thứ tự từ đầu để khai báo dữ liệu, model, loss và optimizer.
3. Chạy cell T3 cuối. Cell này tự chạy năm cấu hình, in metric từng cấu hình và lưu lại biểu đồ.
4. Kiểm tra bảng T3 trong [`task.md`](./task.md) và biểu đồ trong thư mục `outputs`.

Thí nghiệm chạy trên CPU có thể mất vài phút. Không cần tải lại FashionMNIST nếu dữ liệu đã tồn tại trong thư mục `data`.
