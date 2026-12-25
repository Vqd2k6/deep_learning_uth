# Lab 1 · FashionMNIST | Nhóm 09 · T7

## Kết quả Baseline

Sau 10 epoch, mô hình phân loại đúng **8.380/10.000 ảnh** trên tập test. Trong 1.620 dự đoán sai, riêng lớp Shirt có 511 ảnh bị gán nhầm sang lớp khác, chiếm 31,54% tổng số lỗi.

| Chỉ số | Kết quả |
|---|---:|
| Train Loss cuối | 0,4287 |
| Test Loss cuối và thấp nhất | 0,4589 |
| Test Accuracy cuối và cao nhất | 83,80% |
| Thời gian huấn luyện và đánh giá 10 epoch trên CPU | 135,15 giây |
| So sánh đầu ra trước và sau khi nạp lại trọng số | Khớp trên 5 ảnh mẫu |

Khi nạp lại trọng số từ `outputs/t7_baseline.pth` và đánh giá độc lập trên 10.000 ảnh test, mô hình vẫn đạt 83,80% với Test Loss 0,4589. Thời gian trên bao gồm bước đánh giá sau mỗi epoch, không tính thời gian tải dữ liệu và lần kiểm tra độc lập.

## Cấu hình và quá trình huấn luyện

T7 sử dụng 60.000 ảnh train và 10.000 ảnh test của [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist). Mỗi ảnh xám 28 × 28 được chuyển thành tensor trong khoảng [0, 1] bằng ToTensor(). Mạng MLP có hai tầng ẩn 256 và 128 neuron với ReLU, đầu ra gồm 10 logits. Mô hình dùng CrossEntropyLoss, SGD với momentum 0, learning rate 0,01, batch size 64 và seed 42.

Test Accuracy tăng từ 68,14% ở epoch 1 lên 83,80% ở epoch 10, tức tăng 15,66 điểm phần trăm. Ở epoch 6, Test Loss nhích từ 0,5362 lên 0,5366 trong khi Train Loss vẫn giảm. Test Loss sau đó giảm liên tiếp đến epoch 10. Trong phạm vi lần chạy này, chưa thấy dấu hiệu quá khớp kéo dài.

![Train Loss và Test Loss theo epoch](outputs/loss_curve.png)

[Bảng số liệu 10 epoch](outputs/epochs.csv)

## Phân tích lỗi

### Năm cặp lớp dễ nhầm nhất

Hai cột ở giữa thể hiện chiều nhầm lẫn. Chẳng hạn, có 158 ảnh Coat bị dự đoán thành Pullover và 97 ảnh theo chiều ngược lại.

| Lớp A | Lớp B | A → B | B → A | Tổng hai chiều |
|---|---|---:|---:|---:|
| Pullover | Coat | 97 | 158 | **255** |
| T-shirt/top | Shirt | 69 | 173 | **242** |
| Pullover | Shirt | 45 | 158 | **203** |
| Coat | Shirt | 72 | 97 | **169** |
| T-shirt/top | Dress | 58 | 31 | **89** |

Năm cặp trên chiếm 958/1.620 lỗi (59,14%). Pullover và Coat dễ nhầm nhất nếu xét theo cặp. Khi xét riêng từng lớp, Shirt có tỷ lệ nhận diện thấp nhất. Trong 511 ảnh Shirt bị phân loại sai, có 173 ảnh bị nhận thành T-shirt/top, 158 ảnh thành Pullover và 97 ảnh thành Coat. Các loại áo này có đường vai và thân áo khá giống nhau. Ở độ phân giải 28 × 28, những chi tiết như cổ áo hoặc hàng nút có thể khó phân biệt. Đây là giả thuyết cần kiểm tra thêm trên các ảnh dự đoán sai.

![Ma trận nhầm lẫn với nhãn thật theo hàng và nhãn dự đoán theo cột](outputs/t7_confusion_or_errors.png)

### Tỷ lệ nhận diện đúng theo nhãn thật

Mỗi lớp có 1.000 ảnh test. Tỷ lệ đúng theo lớp được tính bằng số dự đoán đúng chia cho số ảnh thực tế của lớp đó (recall).

| Lớp | Đúng | Sai | Tỷ lệ đúng |
|---|---:|---:|---:|
| Shirt | 489 | 511 | 48.90% |
| Coat | 716 | 284 | 71.60% |
| Pullover | 806 | 194 | 80.60% |
| T-shirt/top | 825 | 175 | 82.50% |
| Dress | 871 | 129 | 87.10% |
| Sandal | 905 | 95 | 90.50% |
| Sneaker | 929 | 71 | 92.90% |
| Trouser | 942 | 58 | 94.20% |
| Ankle boot | 942 | 58 | 94.20% |
| Bag | 955 | 45 | 95.50% |

[Ma trận nhầm lẫn dạng CSV](outputs/confusion_matrix.csv)

### Mười ảnh đầu tiên của tập test

Tiêu đề xanh biểu thị dự đoán đúng, tiêu đề đỏ biểu thị dự đoán sai. Các chỉ số trên được tính từ toàn bộ tập test.

![Nhãn dự đoán và nhãn thật](outputs/predictions_vs_actual.png)

## Phạm vi báo cáo

Đây là kết quả riêng của T7. Nhóm cần bổ sung kết quả đã xác nhận của T1–T6 trước khi so sánh các cấu hình và chốt kết luận chung.

## Ghi chú về lần chạy

Notebook chạy bằng Python 3.12 và PyTorch 2.11.0 trên CPU. Bốn tệp dữ liệu được kiểm tra mã MD5 và giải nén vào `data/FashionMNIST/raw` trước khi chạy. Bản torchvision 0.26.0 trên máy dành cho CUDA, nên lần chạy dùng một bản sao Python riêng bỏ qua bước đăng ký toán tử NMS không dùng trong bài. Các ô code gốc được giữ nguyên. Để chạy lại, dùng PyTorch và torchvision tương thích, đặt thư mục làm việc ở gốc dự án để ảnh và trọng số được lưu đúng vào `Lab/lab1/outputs`.
