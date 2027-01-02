# T6 — Báo cáo thí nghiệm siêu tham số và regularization

> **Mục tiêu:** so sánh ảnh hưởng của learning rate, batch size, optimizer và regularization lên mô hình ResNet18 pretrained trên CIFAR-10. Báo cáo tổng hợp các output đã cung cấp trong quá trình chạy trên Google Colab.

## Tóm tắt kết quả

| Nhóm | Cấu hình | Test accuracy cao nhất | Epoch đạt cao nhất | Test loss tại epoch cuối | Nhận xét ngắn |
|---|---|---:|---:|---:|---|
| Baseline | Adam, `lr=1e-3`, batch 64 | 80.63% | 3 | 0.5827 | Mốc đối chiếu |
| Learning rate | Adam, `lr=1e-4`, batch 64 | 78.31% | 5 | 0.6624 | Có vẻ học chậm hơn trong 5 epoch |
| Learning rate | Adam, `lr=1e-2`, batch 64 | 79.13% | 4 | 0.9247 | Kết quả dao động; test loss tăng mạnh ở epoch cuối |
| Batch size | Adam, `lr=1e-3`, batch 32 | **80.87%** | 5 | **0.5654** | Cao nhất trong các cấu hình đã gửi |
| Batch size | Adam, `lr=1e-3`, batch 128 | 80.43% | 4 | 0.5812 | Gần baseline |
| Optimizer | SGD, momentum 0.9, `lr=1e-3`, batch 64* | 80.20% | 5 | 0.5851 | Tăng đều; thấp hơn baseline một chút |
| Weight decay | Adam, `lr=1e-3`, weight decay `1e-4`, batch 64* | 80.03% | 4 | 0.5938 | Chưa thấy cải thiện so với baseline |
| Dropout | Adam, `lr=1e-3`, dropout `p=0.2`, batch 64* | 79.84% | 4 | 0.6076 | Accuracy thấp hơn baseline trong lần chạy này |

`*` Các giá trị này được suy ra từ hướng dẫn thí nghiệm và ngữ cảnh cuộc trao đổi; hãy kiểm tra lại cell cấu hình trong notebook trước khi nộp. Đặc biệt, xác nhận dropout thực tế là `p=0.2`, SGD dùng `lr=1e-3`, và batch size của các lần SGD/regularization là 64.

## 1. Thiết lập chung

Các kết quả được hiểu theo cấu hình baseline đã trao đổi:

| Thành phần | Thiết lập |
|---|---|
| Dataset | CIFAR-10: 50.000 ảnh train, 10.000 ảnh test, 10 lớp |
| Mô hình | ResNet18 với ImageNet pretrained weights |
| Transfer learning | Freeze backbone; thay và huấn luyện `fc` cho 10 lớp |
| Tham số | 11.181.642 tổng; 5.130 trainable theo output notebook baseline |
| Tiền xử lý | Resize ảnh thành `224×224`; normalize theo ImageNet mean/std |
| Loss | CrossEntropyLoss |
| Epoch | 5 |
| Thiết bị | Google Colab, Tesla T4 theo thông tin notebook |
| TensorBoard | Các ảnh chụp được gửi hiển thị tên run `t6_baseline` |

**Giới hạn cần nêu:** chưa có bằng chứng rằng seed được đặt lại trước mỗi lần chạy; vì vậy đây là các lần chạy đơn lẻ, không phải kết quả trung bình qua nhiều seed. Test set được đánh giá sau mỗi epoch và dùng để so sánh cấu hình; do đó các con số này phù hợp cho thực nghiệm học tập, nhưng không phải ước lượng độc lập sau khi chọn siêu tham số. Không có validation set được ghi nhận.

## 2. Ý nghĩa các chỉ số

- **Train Loss / Test Loss:** Cross-entropy loss trung bình trên tập tương ứng; thấp hơn thường biểu thị dự đoán tốt hơn. Loss không phải phần trăm lỗi.
- **Train Accuracy / Test Accuracy:** tỷ lệ ảnh được phân loại đúng, tính theo phần trăm. Test accuracy phản ánh hiệu quả trên các ảnh không dùng để cập nhật trọng số trong epoch đó.
- **Khoảng cách train–test:** chênh lệch giữa chỉ số train và test giúp quan sát khả năng tổng quát hóa. Train tốt hơn test có thể gợi ý overfitting, nhưng chỉ một dấu hiệu không đủ để kết luận chắc chắn.
- **Seconds:** thời gian một epoch được ghi trong output. Thời gian phụ thuộc runtime, tải GPU và cách đo; nên so sánh như tham khảo, không xem là benchmark chính xác.
- **Best test accuracy:** epoch có test accuracy cao nhất trong 5 epoch. Đây là giá trị mô tả kết quả đã quan sát, không nên gọi là hiệu năng test cuối cùng không thiên lệch vì test set đã được xem nhiều lần.

## 3. Thí nghiệm baseline

**Cấu hình:** ResNet18 pretrained/freeze, Adam, `lr=1e-3`, batch size 64, không dropout, weight decay mặc định bằng 0, 5 epoch.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8209 | 0.6330 | 73.22% | 78.06% | 115.09 |
| 2 | 0.6182 | 0.6027 | 78.71% | 79.40% | 112.10 |
| 3 | 0.5893 | **0.5749** | 79.64% | **80.63%** | 112.63 |
| 4 | 0.5782 | 0.5799 | 80.00% | 80.47% | 114.24 |
| 5 | **0.5660** | 0.5827 | **80.41%** | 80.41% | 113.63 |

**Đánh giá:** Test accuracy tốt nhất là 80.63% ở epoch 3; đến epoch 5 train loss tiếp tục giảm nhưng test loss tăng so với epoch 3. Đây là dấu hiệu cần theo dõi, nhưng 5 epoch chưa đủ để khẳng định overfitting rõ rệt.

![Output chỉ số baseline theo epoch](../outputs/members/t6_baseline_metrics.png)

## 4. Thí nghiệm learning rate

### 4.1 Adam với `lr=1e-4`

**Thay đổi so với baseline:** chỉ giảm learning rate từ `1e-3` xuống `1e-4`; giữ batch size 64.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.5347 | 1.0664 | 54.38% | 71.77% | 109.29 |
| 2 | 0.9447 | 0.8341 | 73.38% | 75.29% | 106.87 |
| 3 | 0.7946 | 0.7416 | 75.96% | 76.95% | 109.02 |
| 4 | 0.7280 | 0.6935 | 76.94% | 77.71% | 113.91 |
| 5 | **0.6863** | **0.6624** | **77.82%** | **78.31%** | 109.44 |

**Đánh giá:** Các loss giảm và accuracy tăng qua từng epoch, nhưng đến epoch 5 accuracy vẫn thấp hơn baseline. Điều này phù hợp với khả năng learning rate nhỏ cập nhật chậm trong ngân sách 5 epoch; không chứng minh rằng `1e-4` kém hơn nếu được huấn luyện lâu hơn.

![Output chỉ số learning rate 1e-4 theo epoch](../outputs/members/t6_lr_1e-4_metrics.png)

### 4.2 Adam với `lr=1e-2`

**Thay đổi so với baseline:** chỉ tăng learning rate từ `1e-3` lên `1e-2`; giữ batch size 64.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8575 | 0.9407 | 72.73% | 72.93% | 113.91 |
| 2 | 0.8144 | 0.7985 | 75.69% | 76.34% | 115.06 |
| 3 | 0.8189 | 0.7247 | 76.30% | 78.44% | 114.33 |
| 4 | 0.8241 | **0.7160** | 76.54% | **79.13%** | 113.91 |
| 5 | 0.8243 | 0.9247 | **76.55%** | 75.25% | 113.61 |

**Đánh giá:** Accuracy test cao nhất là 79.13% ở epoch 4, sau đó giảm xuống 75.25%; test loss cũng tăng lên 0.9247 ở epoch 5. Trong lần chạy này, `1e-2` có dấu hiệu cập nhật quá mạnh/không ổn định so với `1e-3`. Cần tránh kết luận tổng quát chỉ từ một lần chạy.

![Output chỉ số learning rate 1e-2 theo epoch](../outputs/members/t6_lr_1e-2_metrics.png)

Ảnh TensorBoard bên dưới là ảnh chụp được gửi kèm lần chạy này. Giao diện đặt tên run `t6_baseline`, vì vậy ảnh là minh họa các scalar đang hiển thị, **không xác nhận run được gắn nhãn `lr=1e-2`**.

![TensorBoard được gửi cùng thí nghiệm learning rate 1e-2](../outputs/members/t6_lr_1e-2_tensorboard.png)

### 4.3 Nhận xét nhóm learning rate

Trong ba mức learning rate đã thử, `1e-3` cho test accuracy cao nhất (80.63%, epoch 3). `1e-4` cải thiện liên tục nhưng đạt 78.31% tại epoch 5; `1e-2` đạt 79.13% ở epoch 4 rồi suy giảm rõ ở epoch cuối. Với thời lượng 5 epoch, `1e-3` là lựa chọn tốt nhất trong các cấu hình quan sát được.

## 5. Thí nghiệm batch size

Các thí nghiệm giữ Adam, `lr=1e-3`, cùng ResNet18 và dataset; chỉ thay batch size. Batch size 64 là baseline.

### 5.1 Batch size 32

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7978 | 0.6217 | 73.39% | 78.62% | 113.59 |
| 2 | 0.6403 | 0.5965 | 77.97% | 79.57% | 115.69 |
| 3 | 0.6174 | 0.5722 | 78.66% | 80.75% | 114.59 |
| 4 | 0.6111 | 0.5803 | 78.88% | 80.36% | 117.24 |
| 5 | **0.6011** | **0.5654** | **79.39%** | **80.87%** | 114.09 |

**Đánh giá:** Batch 32 đạt test accuracy cao nhất toàn bộ thí nghiệm đã gửi: 80.87% ở epoch 5. Test loss cuối cũng thấp nhất trong nhóm batch size. So với baseline batch 64, accuracy cao nhất tăng 0.24 điểm phần trăm; mức chênh nhỏ và cần nhiều lần chạy để xác định có ổn định hay không.

![Output chỉ số batch size 32 theo epoch](../outputs/members/t6_batch_32_metrics.png)

![TensorBoard được gửi cùng thí nghiệm batch size 32](../outputs/members/t6_batch_32_tensorboard.png)

### 5.2 Batch size 64 — baseline

Baseline đạt 80.63% test accuracy ở epoch 3 và 80.41% ở epoch 5. Đây là đối chứng trực tiếp cho batch 32 và 128.

### 5.3 Batch size 128

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9001 | 0.6726 | 71.76% | 77.66% | 113.32 |
| 2 | 0.6241 | 0.6067 | 78.98% | 79.45% | 113.00 |
| 3 | 0.5841 | 0.5947 | 80.10% | 79.49% | 112.87 |
| 4 | **0.5689** | **0.5759** | 80.38% | **80.43%** | 112.96 |
| 5 | 0.5571 | 0.5812 | **80.81%** | 80.03% | 113.30 |

**Đánh giá:** Batch 128 đạt cao nhất 80.43% ở epoch 4. Tại epoch 5 train accuracy còn tăng nhưng test accuracy giảm nhẹ, một khoảng cách train/test xuất hiện. Thời gian mỗi epoch gần với các cấu hình còn lại trong số liệu đã gửi.

![Output chỉ số batch size 128 theo epoch](../outputs/members/t6_batch_128_metrics.png)

![TensorBoard được gửi cùng thí nghiệm batch size 128](../outputs/members/t6_batch_128_tensorboard.png)

### 5.4 Nhận xét nhóm batch size

| Batch size | Test accuracy cao nhất | Epoch tốt nhất | Test loss tại epoch tốt nhất |
|---:|---:|---:|---:|
| 32 | **80.87%** | 5 | **0.5654** |
| 64 | 80.63% | 3 | 0.5749 |
| 128 | 80.43% | 4 | 0.5759 |

Batch size 32 nhỉnh hơn trong lần chạy quan sát được. Không thấy khác biệt thời gian lớn trong output; tuy vậy chỉ một lần chạy mỗi cấu hình và thời gian có thể chịu ảnh hưởng từ runtime Colab, nên chưa thể kết luận batch 32 nhanh hơn hoặc tốt hơn một cách tổng quát.

## 6. Thí nghiệm optimizer: SGD + momentum

**Cấu hình được hiểu:** SGD, momentum `0.9`, `lr=1e-3`, batch size 64, các thành phần khác như baseline. Xác nhận lại learning rate và batch size trong notebook.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9683 | 0.7014 | 70.03% | 77.20% | 112.05 |
| 2 | 0.6783 | 0.6329 | 77.46% | 78.78% | 111.23 |
| 3 | 0.6300 | 0.6164 | 78.89% | 79.13% | 111.32 |
| 4 | 0.6086 | 0.5928 | 79.50% | 79.99% | 112.20 |
| 5 | **0.5951** | **0.5851** | **79.91%** | **80.20%** | 110.99 |

**Đánh giá:** SGD + momentum tăng test accuracy qua từng epoch và đạt 80.20% ở epoch 5. Kết quả gần baseline nhưng thấp hơn mức tốt nhất của Adam baseline 0.43 điểm phần trăm. Đây là so sánh đúng cho hai cấu hình cụ thể đã chạy; chưa chứng minh Adam luôn tốt hơn SGD vì mỗi optimizer có thể cần learning rate phù hợp riêng.

![Output chỉ số SGD momentum 0.9 theo epoch](../outputs/members/t6_sgd_momentum_metrics.png)

![TensorBoard được gửi cùng thí nghiệm SGD momentum 0.9](../outputs/members/t6_sgd_momentum_tensorboard.png)

## 7. Thí nghiệm regularization

### 7.1 Weight decay `1e-4`

**Cấu hình được hiểu:** Adam, `lr=1e-3`, weight decay `1e-4`, batch size 64; các thành phần khác như baseline. Kiểm tra lại cấu hình optimizer trong notebook.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9655 | 0.7015 | 70.28% | 77.65% | 112.79 |
| 2 | 0.6748 | 0.6355 | 77.66% | 79.10% | 113.10 |
| 3 | 0.6305 | 0.6076 | 78.91% | 79.77% | 113.03 |
| 4 | 0.6082 | 0.5985 | **79.22%** | **80.03%** | 111.51 |
| 5 | **0.5930** | **0.5938** | 79.78% | 79.99% | 112.19 |

**Đánh giá:** Weight decay đạt cao nhất 80.03% ở epoch 4; thấp hơn baseline 0.60 điểm phần trăm. Test loss tiếp tục giảm nhẹ đến epoch 5 trong khi test accuracy gần như giữ nguyên. Lần chạy này không cho thấy weight decay cải thiện accuracy, nhưng vẫn có thể ảnh hưởng đến ổn định/tổng quát hóa ở các lần chạy khác.

![Output chỉ số weight decay 1e-4 theo epoch](../outputs/members/t6_weight_decay_1e-4_metrics.png)

### 7.2 Dropout

**Cấu hình được suy ra:** Dropout `p=0.2` trước lớp phân loại, Adam, `lr=1e-3`, batch size 64; các thành phần khác như baseline. Vì giá trị `p` không được ghi kèm ảnh kết quả, **hãy xác nhận trong cell notebook** trước khi dùng con số này như cấu hình đã kiểm chứng.

| Epoch | Train Loss | Test Loss | Train Acc. | Test Acc. | Thời gian (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0324 | 0.7092 | 66.68% | 77.38% | 111.64 |
| 2 | 0.7600 | 0.6455 | 74.19% | 78.67% | 111.79 |
| 3 | 0.7249 | 0.6257 | 75.03% | 79.24% | 110.84 |
| 4 | 0.7079 | **0.6090** | 75.66% | **79.84%** | 111.81 |
| 5 | **0.6917** | 0.6076 | **76.27%** | 79.36% | 111.81 |

**Đánh giá:** Test accuracy cao nhất là 79.84% ở epoch 4, thấp hơn baseline 0.79 điểm phần trăm. Dropout thường làm giảm độ chính xác train; ở đây train accuracy cuối là 76.27%, thấp hơn test accuracy 79.36%. Điều này chưa đủ để kết luận dropout ngăn overfitting hiệu quả, vì baseline cũng không cho thấy khoảng cách train–test lớn và chỉ có một lần chạy.

![Output chỉ số Dropout theo epoch](../outputs/members/t6_dropout_metrics.png)

## 8. So sánh tổng hợp và kết luận

### 8.1 Xếp hạng theo test accuracy cao nhất đã quan sát

| Thứ tự | Cấu hình | Test accuracy tốt nhất | Epoch | So với baseline |
|---:|---|---:|---:|---:|
| 1 | Adam, `lr=1e-3`, batch 32 | **80.87%** | 5 | +0.24 điểm % |
| 2 | Adam, `lr=1e-3`, batch 64 (baseline) | 80.63% | 3 | — |
| 3 | Adam, `lr=1e-3`, batch 128 | 80.43% | 4 | −0.20 điểm % |
| 4 | SGD momentum 0.9* | 80.20% | 5 | −0.43 điểm % |
| 5 | Weight decay `1e-4`* | 80.03% | 4 | −0.60 điểm % |
| 6 | Dropout `p=0.2`* | 79.84% | 4 | −0.79 điểm % |
| 7 | Adam, `lr=1e-2` | 79.13% | 4 | −1.50 điểm % |
| 8 | Adam, `lr=1e-4` | 78.31% | 5 | −2.32 điểm % |

`*` Cấu hình được suy ra theo ngữ cảnh và cần xác nhận trong notebook.

### 8.2 Đánh giá chung

1. **Learning rate:** `1e-3` là mức cho kết quả tốt nhất trong ba mức đã thử. `1e-4` cải thiện đều nhưng có thể cần thêm epoch; `1e-2` suy giảm ở epoch cuối.
2. **Batch size:** batch 32 cho kết quả cao nhất trong các lần chạy đã gửi, nhưng chênh lệch với batch 64 nhỏ (0.24 điểm phần trăm). Cần nhiều seed hơn để đánh giá độ ổn định.
3. **Optimizer:** SGD + momentum đạt kết quả khá gần Adam trong 5 epoch. Cấu hình so sánh dùng cùng learning rate theo baseline; đây chưa chắc là learning rate tối ưu cho SGD.
4. **Regularization:** weight decay và dropout không vượt baseline về test accuracy trong các lần chạy này. Không nên kết luận chúng không hữu ích; hiệu quả phụ thuộc mức regularization, vị trí dropout, chiến lược fine-tuning và độ khó overfit.
5. **Kết quả tốt nhất quan sát được:** Adam, `lr=1e-3`, batch size 32 — test accuracy 80.87%, test loss 0.5654 tại epoch 5. Đây là kết quả tốt nhất trong các output được cung cấp, không phải tuyên bố về hiệu năng tối ưu nói chung.

### 8.3 Hạn chế và tránh diễn giải sai

- Mỗi cấu hình mới chỉ có một lần chạy; không có độ lệch chuẩn hay khoảng tin cậy.
- Nếu không khởi tạo model mới và đặt lại seed trước mỗi thí nghiệm, kết quả có thể bị ảnh hưởng bởi trọng số lớp phân loại và thứ tự dữ liệu từ lần chạy trước. Xác nhận trong notebook rằng mỗi cấu hình khởi tạo model pretrained mới.
- Các ảnh TensorBoard được gửi đều hiện run tên `t6_baseline`. Vì vậy không thể xác định chắc chắn từ ảnh rằng từng đường cong thuộc batch size/optimizer/regularization nào. Các ảnh được đặt cạnh đúng thí nghiệm theo ngữ cảnh gửi, nhưng chỉ output epoch có thể dùng làm nguồn số liệu được gắn nhãn cấu hình.
- Muốn biểu đồ so sánh đáng tin cậy, mỗi cấu hình cần ghi vào logdir riêng, ví dụ `runs/t6_baseline`, `runs/t6_lr_1e-4`, `runs/t6_batch_32`, thay vì tái sử dụng cùng logdir.
- Báo cáo chưa có ảnh confusion matrix, phân tích từng lớp, validation set, VRAM, hay inference latency; không đưa ra kết luận về các khía cạnh này.

## 9. Danh mục ảnh và cách đọc

Các ảnh output chỉ số dưới đây là ảnh chụp các dòng log epoch. Ảnh TensorBoard là ảnh giao diện Scalars được gửi cùng lần chạy; do tên run đều hiển thị `t6_baseline`, không dùng chúng để khẳng định đường cong có nhãn cấu hình riêng.

| Tên ảnh trong repository | Nội dung |
|---|---|
| `outputs/t6_baseline_metrics.png` | Output epoch của baseline Adam `lr=1e-3`, batch 64 |
| `outputs/t6_lr_1e-4_metrics.png` | Output epoch của Adam `lr=1e-4`, batch 64 |
| `outputs/t6_lr_1e-2_metrics.png` | Output epoch của Adam `lr=1e-2`, batch 64 |
| `outputs/t6_lr_1e-2_tensorboard.png` | Ảnh TensorBoard gửi cùng kết quả `lr=1e-2`; run label trên ảnh là `t6_baseline` |
| `outputs/t6_batch_32_metrics.png` | Output epoch của batch size 32 |
| `outputs/t6_batch_32_tensorboard.png` | Ảnh TensorBoard gửi cùng kết quả batch 32; run label trên ảnh là `t6_baseline` |
| `outputs/t6_batch_128_metrics.png` | Output epoch của batch size 128 |
| `outputs/t6_batch_128_tensorboard.png` | Ảnh TensorBoard gửi cùng kết quả batch 128; run label trên ảnh là `t6_baseline` |
| `outputs/t6_sgd_momentum_metrics.png` | Output epoch của SGD + momentum 0.9 |
| `outputs/t6_sgd_momentum_tensorboard.png` | Ảnh TensorBoard gửi cùng kết quả SGD; run label trên ảnh là `t6_baseline` |
| `outputs/t6_weight_decay_1e-4_metrics.png` | Output epoch của weight decay `1e-4` |
| `outputs/t6_dropout_metrics.png` | Output epoch của thí nghiệm Dropout; xác nhận `p` trong notebook |

Ảnh đã được lưu trong `Lab/lab2/outputs/` và được nhúng tại phần thí nghiệm tương ứng. Không đưa log event thô trong `runs/` hoặc dữ liệu CIFAR-10 vào báo cáo.
