# Tổng hợp Đáp án Tự vấn đáp — `Lab2_E2E/lab2_e2e_v1.ipynb`

> **Nguồn:** Toàn bộ 10 mục (`25` câu hỏi tự vấn đáp) trong [lab2_e2e_v1.ipynb](file:///Users/vqd2k6/Desktop/DeepLearning/Lab2_E2E/lab2_e2e_v1.ipynb), đối chiếu với số liệu thực chạy trên `Tesla T4` (`44,781` ảnh `train` sau lọc trùng, `5,000` ảnh `val`, `10,000` ảnh `test`, `5` epochs).  
> **Kết quả buổi tự chấm trực tiếp:** **`147.0 / 250`** (`58.8%` ≈ `5.9 / 10`).

---

## Bảng điểm theo từng mục (lần vấn đáp đầu)

| Mục | Nội dung | Cell | Điểm | Tỷ lệ | Ưu tiên ôn lại |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | Define, config và thiết bị (2 câu) | Cell 4 | `7.5 / 20` | `38%` | Cao (`CE = ln(C)`) |
| **2** | Load `train`, kiểm tra và làm sạch (2 câu) | Cell 7 | `18.0 / 20` | **`90%`** | Vững |
| **3** | EDA và giả thuyết (2 câu) | Cell 10 | `14.5 / 20` | `73%` | Trung bình |
| **4** | Chia dữ liệu, lọc trùng và transforms (3 câu) | Cell 16 | `27.5 / 30` | **`92%`** | Vững |
| **5** | Model pre-trained và thay head (3 câu) | Cell 22 | `9.5 / 30` | `32%` | Cao (VGG16, DenseNet) |
| **6** | Vòng lặp train và chạy thử (3 câu) | Cell 29 | `8.5 / 30` | `28%` | Cao (`BatchNorm`, `zero_grad`) |
| **7** | Tám lượt chạy và TensorBoard (3 câu) | Cell 37 | `27.5 / 30` | **`92%`** | Vững |
| **8** | Phân tích lỗi trên `val` và cải tiến (3 câu) | Cell 49 | `17.0 / 30` | `57%` | Trung bình (Grad-CAM) |
| **9** | Chốt model và mở `test` một lần (2 câu) | Cell 52 | `12.5 / 20` | `63%` | Trung bình (`val` vs `test`) |
| **10** | Lưu, load lại và dự đoán một ảnh (2 câu) | Cell 57 | `4.5 / 20` | `23%` | Cao (`eval()`, checkpoint) |

---

## Mục 1. Define, config và thiết bị *(Cell 4)*

### 1.1. Vì sao accuracy dùng được ở đây, nhưng không đủ khi dữ liệu lệch lớp?
- **Dùng được trên CIFAR-10** vì 10 lớp cân bằng nhau (`5,000` ảnh/lớp trong `train`) và không có chi phí lỗi bất đối xứng đặc biệt giữa các lớp.
- **Không đủ khi lệch lớp** vì một mô hình tầm thường **luôn dự đoán toàn bộ là lớp đa số** vẫn đạt accuracy rất cao (ví dụ `99%` nếu chỉ `1%` mẫu dương tính), nhưng lại **bỏ sót hoàn toàn lớp thiểu số** (`Recall = 0`).
- Ngoài ra, ở các bài toán như phát hiện bệnh hay gian lận, **chi phí lỗi bất đối xứng** (`False Negative` nguy hiểm hơn nhiều so với `False Positive`).
- **Metric thay thế / đi kèm:** `Precision`, `Recall`, `F1` / `Macro F1` (Lab 2 dùng kèm `Macro F1` để phát hiện lớp bị bỏ rơi), `PR-AUC`.

### 1.2. Model phân loại 10 lớp đoán ngẫu nhiên thì cross-entropy bằng bao nhiêu?
- Với bài toán phân loại $C$ lớp (một nhãn đúng duy nhất), `Cross-Entropy Loss` (dùng logarit tự nhiên $\ln$ như `nn.CrossEntropyLoss` trong PyTorch) là:
  $$\text{CE} = -\sum_{i=1}^{C} y_i \ln(p_i) = -\ln(p_{\text{đúng}})$$
- Đoán ngẫu nhiên đều trên $C = 10$ lớp $\Rightarrow$ $p_{\text{đúng}} = \frac{1}{10} = 0.1$:
  $$\text{CE} = -\ln(0.1) = \ln(10) \approx \mathbf{2.3026}$$
- **Mẹo nhớ:** Đoán ngẫu nhiên $C$ lớp cân bằng $\Rightarrow$ $\text{loss} \approx \ln(C)$ (2 lớp $\approx 0.69$, 10 lớp $\approx 2.30$).

---

## Mục 2. Load `train`, kiểm tra và làm sạch *(Cell 7)*

### 2.1. Vì sao load `test` sớm, dù chỉ để "xem qua", cũng có thể làm sai lệch kết quả?
- `test` đại diện cho dữ liệu tương lai chưa từng thấy (*unseen data*).
- Chỉ cần xem qua cũng gây **rò rỉ dữ liệu gián tiếp qua con người (*human-in-the-loop data leakage / confirmation bias*)**: ta vô tình đưa định kiến từ `test` vào các quyết định chọn tiền xử lý, augmentation, kiến trúc hay hyperparameter.
- **Hậu quả:** điểm `test` bị **lạc quan giả tạo** (*over-optimistic*), mất giá trị đo lường khả năng tổng quát hóa (*generalization*).

### 2.2. SHA-256 không phát hiện được loại ảnh trùng nào?
- SHA-256 là hàm băm mật mã học (*exact-match only*): chỉ cần lệch **1 bit / 1 pixel** là ra chuỗi hash hoàn toàn khác (*avalanche effect*).
- Nó **không** phát hiện được **ảnh gần trùng (*near-duplicates*)** — ví dụ ảnh bị thay đổi độ sáng, lật/xoay, nén lại JPEG, resize/crop nhẹ, thêm nhiễu, hoặc cùng một vật thể chụp lệch góc nhỏ.
- **Cách phát hiện thay thế:** `perceptual hash` (`pHash`, `dHash`) hoặc **`cosine similarity` trên feature embedding** (Lab 2 dùng ngưỡng `cosine > 0.90` và loại `219` ảnh `train` gần trùng `val`).

---

## Mục 3. EDA và giả thuyết *(Cell 10)*

### 3.1. Vì sao phải viết giả thuyết ra trước khi thấy kết quả?
- **Chống *hindsight bias* (thiên kiến hậu nghiệm)** và **HARKing** (*Hypothesizing After the Results are Known* — biết kết quả rồi mới bịa lý do cho khớp).
- Đảm bảo quy trình khoa học kiểm chứng được đúng/sai: khi một giả thuyết bị **bác bỏ**, đó là tín hiệu quý giúp phát hiện chỗ hiểu sai dữ liệu hoặc bug trong pipeline.

### 3.2. Mean/std của CIFAR-10 gần ImageNet. Điều đó giúp gì cho transfer learning?
- Phân phối cường độ sáng và màu đầu vào giữa hai bộ dữ liệu gần khớp nhau (**ít *domain shift / covariate shift***).
- Nhờ đó, ta có thể chuẩn hóa trực tiếp bằng `mean/std` của ImageNet mà không làm lệch phân phối *activation* ở các tầng đầu — đặc biệt quan trọng khi **Freeze**, vì bộ lọc `conv` lẫn `running_mean / running_var` của `BatchNorm` đều kỳ vọng đúng phân phối ImageNet.
- Kết quả: tận dụng tốt đặc trưng pre-trained, **hội tụ nhanh và ổn định hơn**, không biến quá trình *fine-tuning* thành "đập đi xây lại" trọng số.

---

## Mục 4. Chia dữ liệu, lọc ảnh trùng và transforms *(Cell 16)*

### 4.1. Vì sao không augment `val`?
- `val` đóng vai trò **thước đo cố định (*deterministic*)** mô phỏng dữ liệu thực tế để chọn model.
- Nếu augment ngẫu nhiên trên `val`, mỗi epoch/model bị chấm trên một tập biến đổi hơi khác nhau $\rightarrow$ gây nhiễu, mất công bằng khi so sánh và làm lệch phân phối so với ảnh gốc lúc triển khai.

### 4.2. Nếu không lọc ảnh trùng, `val` accuracy lệch theo hướng nào?
- Lệch theo hướng **TĂNG (lạc quan giả tạo)** do **rò rỉ dữ liệu (*train–val leakage*)**.
- Model chỉ cần **học thuộc (*memorize*)** ảnh trùng giữa `train` và `val` vẫn đoán đúng trên `val`, khiến `val accuracy` bị thổi phồng và có thể dẫn đến chọn nhầm model overfit nhất.

### 4.3. Với ảnh `32×32`, feature map cuối của ResNet18 còn kích thước bao nhiêu? Với `224×224` thì sao?
- ResNet18 có **5 lần giảm kích thước một nửa** (`conv1` stride 2, `maxpool` stride 2, `layer2` stride 2, `layer3` stride 2, `layer4` stride 2) $\Rightarrow$ tổng stride = $2^5 = 32$.
  - Ảnh **`32×32`** $\rightarrow$ $32 / 32 = \mathbf{1\times 1}$ *(trước `avgpool`, mất hết thông tin không gian chi tiết)*.
  - Ảnh **`224×224`** $\rightarrow$ $224 / 32 = \mathbf{7\times 7}$ *(khớp thiết kế gốc của ResNet18, đồng thời giúp **Grad-CAM** có bản đồ nhiệt `7×7` đủ chi tiết)*.

---

## Mục 5. Model pre-trained và thay head *(Cell 22)*

### 5.1. Vì sao VGG16 có hơn 130 triệu tham số? Phần lớn nằm ở tầng nào?
- Khác với ResNet18 (dùng `AdaptiveAvgPool2d(1,1)` thu về vector `512`), **VGG16 `Flatten` toàn bộ feature map `512 × 7 × 7 = 25,088`** rồi nối thẳng vào 2 tầng **Fully Connected (`classifier`)** rất lớn:
  - Backbone conv (`features`): ~`14.7M` (~`11%`).
  - `classifier[0]` (`Linear(25088 → 4096)`): **`102.8M`** (~`76.5%` tổng cả mạng).
  - `classifier[3]` (`Linear(4096 → 4096)`): **`16.8M`**.
  - `classifier[6]` (`Linear(4096 → 10)`): **`40,970`** *(cột "được học" khi Freeze)*.
- Tổng cộng **`134,301,514`** tham số — **~89% nằm ở tầng `Linear` / `classifier`**, không phải ở backbone conv.

### 5.2. Khi Freeze ResNet18, tầng `fc` có `512 × 10 + 10` tham số. Từng số đến từ đâu?
- `fc` là `nn.Linear(in_features=512, out_features=10)` tính $y = Wx + b$:
  - **`512`**: số chiều đặc trưng đầu ra sau `AdaptiveAvgPool2d(1, 1)` của ResNet18.
  - **`10`**: số lớp đầu ra của CIFAR-10.
  - **`512 × 10 = 5,120`**: số phần tử của ma trận trọng số $W$.
  - **`+ 10`**: **`10` hệ số `bias` ($b$)** — mỗi lớp đầu ra có 1 bias riêng.
  - Tổng cộng **`5,130`** tham số được học.

### 5.3. DenseNet121 ít tham số hơn ResNet18. Nó có chạy nhanh hơn không?
- **KHÔNG** — kết quả thực chạy trên `Tesla T4` (Cell 33):
  - `1_resnet18_freeze`: `11,181,642` tham số $\rightarrow$ **`42.2 giây/epoch`**.
  - `3_densenet121_freeze`: `6,964,106` tham số *(chỉ bằng ~62%)* $\rightarrow$ **`147.9 giây/epoch`** (**chậm gấp `3.5×`**).
- **Lý do (ít tham số $\neq$ chạy nhanh):** DenseNet121 **sâu hơn nhiều** (chi phí gọi kernel tuần tự) và liên tục **nối kênh (`concat`)** tạo ra rất nhiều tensor trung gian, dẫn đến **nghẽn băng thông bộ nhớ VRAM (*memory-bandwidth bound*)**.

---

## Mục 6. Vòng lặp train và chạy thử *(Cell 29)*

### 6.1. Nếu để backbone ở `train()` khi Freeze, trọng số conv không đổi nhưng kết quả vẫn khác. Vì sao?
- Dù `requires_grad = False`, vẫn có **2 tầng tự đổi hành vi theo `train()` / `eval()`**:
  1. **`BatchNorm`** *(ResNet18, DenseNet121)*: ở `train()`, nó vẫn **cập nhật `running_mean` và `running_var`** theo batch CIFAR-10 và chuẩn hóa bằng thống kê của batch hiện tại (thay vì giữ thống kê ImageNet) $\rightarrow$ làm lệch dần đặc trưng đi vào `fc`.
  2. **`Dropout`** *(VGG16)*: ở `train()`, nó vẫn ngẫu nhiên **tắt bớt neuron** $\rightarrow$ làm nhiễu đặc trưng đầu ra.
- Do đó trong `train_one_epoch()`, Lab 2 gọi `model.eval()` cho toàn mạng trước, rồi chỉ bật `.train()` lại cho đúng các tầng trong `paths`.

### 6.2. Vì sao loss ban đầu xấp xỉ `ln(10)`?
- Tầng `fc` mới thay được khởi tạo ngẫu nhiên nên xác suất ban đầu gán cho mỗi lớp đều xấp xỉ `1/10 = 0.1`.
- Qua `Cross-Entropy Loss`: $-\ln(0.1) = \ln(10) \approx 2.303$.
- Đây là **sanity check** cơ bản (Cell 26: `Loss: [2.616, 2.044, 1.647] | ln(10) = 2.303`).

### 6.3. Bỏ `optimizer.zero_grad()` thì gradient sẽ ra sao?
- Trong PyTorch, `loss.backward()` **cộng dồn (*accumulate*)** gradient mới vào `param.grad` cũ chứ **không ghi đè**.
- Nếu bỏ `optimizer.zero_grad()`, gradient các batch trước tiếp tục cộng dồn $\rightarrow$ độ lớn gradient phình to, hướng cập nhật bị lẫn gradient lỗi thời $\rightarrow$ loss dao động mạnh, hội tụ kém hoặc phân kỳ (`NaN`).
- *(Người ta chỉ chủ ý không gọi `zero_grad()` mỗi batch khi làm kỹ thuật **gradient accumulation** để giả lập batch size lớn khi thiếu VRAM.)*

---

## Mục 7. Tám lượt chạy và TensorBoard *(Cell 37)*

### 7.1. `lr = 1e-2` và `lr = 1e-4` khác nhau thế nào trên đường loss? Cái nào chưa hội tụ?
- **`6_lr_1e-2` (`val loss: 0.446 → 0.476 → 0.563 → 0.631 → 0.487`):** tụt nhanh ở epoch 1 nhưng sau đó **dao động ziczac / bật ngược** vì bước cập nhật quá lớn làm văng qua đáy minimum.
- **`5_lr_1e-4` (`val loss: 0.824 → 0.598 → 0.514 → 0.468 → 0.441`):** giảm mượt nhưng chậm, hết epoch 5 vẫn đang dốc xuống $\rightarrow$ **`lr = 1e-4` là cái chưa hội tụ** (cần thêm epoch).

### 7.2. Khi mở `layer4`, khoảng cách giữa train và val accuracy thay đổi ra sao? Điều đó nói gì về overfitting?
- `1_resnet18_freeze`: `train 88.02%` − `val 87.88%` = **`0.14` điểm %** *(gần như không overfit)*.
- `4_resnet18_layer4`: `train 99.86%` − `val 93.60%` = **`6.26` điểm %** *(và `val loss` chạm đáy ở **epoch 2 = `0.193`** rồi tăng dần lên **`0.238`** ở epoch 5)*.
- **Kết luận:** mở `layer4` giúp tăng năng lực mô hình mạnh, nhưng đồng thời gây **overfitting rõ rệt**. *(Để tách riêng tác dụng của `layer4`, cần so `4_resnet18_layer4` `93.60%` với `5_lr_1e-4` `85.84%` cùng `lr = 1e-4`.)*

### 7.3. Batch size 128 có ít bước cập nhật hơn 32 bao nhiêu lần trong một epoch?
- Ít hơn **`128 / 32 = 4` lần**.
- Cụ thể trên `44,781` ảnh `train`: `bs = 32` có `1,400` bước/epoch, `bs = 128` chỉ có `350` bước/epoch.

---

## Mục 8. Phân tích lỗi trên `val` và vòng cải tiến *(Cell 49)*

### 8.1. Nếu cải tiến chỉ tăng `0,3` điểm %, bạn có kết luận nó tốt hơn không? Vì sao?
- **Không vội kết luận.** Mỗi cấu hình chỉ chạy **1 `seed`**, nên `0.3%` rất dễ chỉ là **nhiễu ngẫu nhiên**.
- Trên `val = 5,000` ảnh, `0.3%` chỉ tương đương **`15` ảnh**; trong khi sai số chuẩn nhị thức quanh `94%` đã là $\sqrt{\frac{0.94 \times 0.06}{5000}} \approx \mathbf{0.34\%}$.
- Muốn kết luận chắc chắn phải **chạy lặp nhiều `seed`** (báo cáo `mean ± std`) hoặc kiểm định thống kê (ví dụ **McNemar's test**).

### 8.2. Vì sao phân tích lỗi phải làm trên `val`, không phải `test`?
- Vì phân tích lỗi dùng để **quyết định bước cải tiến tiếp theo** (đổi kiến trúc, mở thêm tầng, thêm augmentation...).
- Nếu nhìn lỗi trên `test` rồi quay lại sửa model, bạn đang **tối ưu gián tiếp trên `test` (*test-set leakage*)** khiến điểm `test` cuối cùng mất tính khách quan.

### 8.3. Grad-CAM cần gradient theo feature map. Vì sao vẫn tính được khi mọi trọng số backbone đã bị khóa?
- Cần phân biệt **trọng số (`W`)** và **feature map (`A` — tensor kích hoạt trung gian)**:
  - Khóa `W.requires_grad = False` chỉ khiến PyTorch **không tính/không lưu `W.grad`** để cập nhật trọng số backbone.
  - Vì feature map $A$ đi tiếp vào `fc` (nơi có `requires_grad = True`), theo **quy tắc dây chuyền (*chain rule*)**, PyTorch vẫn truyền gradient ngược từ điểm lớp $y^c$ về $A$ để tính $\frac{\partial y^c}{\partial A}$ — **mà không hề thay đổi bất kỳ trọng số nào trong backbone**.

---

## Mục 9. Chốt model và mở `test` một lần *(Cell 52)*

### 9.1. Vì sao `val` accuracy thường cao hơn `test` một chút, dù cả hai đều không dùng để train?
- Do **`val` được dùng nhiều lần để chọn model và chọn checkpoint tốt nhất (`best_epoch`)** (9 lượt × 5 epoch = 45 lần đánh giá).
- Luôn nhặt đỉnh cao nhất trên `val` sinh ra **thiên kiến lạc quan (*selection bias / overfitting nhẹ vào `val`*)**.
- Thực tế ở Lab 2 (`9_improvement`): `val = 94.16%` vs `test = 93.46%` (chênh **`0.70` điểm %**).

### 9.2. Thấy `test` thấp rồi quay lại chỉnh `lr` thì sai ở đâu?
- Sai nghiêm trọng ở chỗ **phá vỡ tính độc lập của tập `test` (*test-set leakage*)**.
- Ngay khi dùng điểm `test` để chọn hay chỉnh `lr`, tập `test` tự động biến thành **tập `val` thứ hai**, và con số báo cáo cuối cùng không còn là thước đo trung thực trên dữ liệu chưa từng thấy. *(Nếu buộc phải tối ưu tiếp, cần một tập `test` mới tinh.)*

---

## Mục 10. Lưu, load lại và dự đoán một ảnh *(Cell 57)*

### 10.1. Nếu quên `model.eval()` trước khi dự đoán một ảnh, `BatchNorm` sẽ gây lỗi gì?
- Với **`batch_size = 1`** ở chế độ `train()`, `BatchNorm` cố tính phương sai (`var`) trên đúng 1 mẫu nên không xác định được $\rightarrow$ PyTorch **báo lỗi `ValueError: Expected more than 1 value per channel when training` và crash ngay lập tức**.
- Nếu batch > 1 ở chế độ `train()`, nó sẽ chuẩn hóa bằng `mean/var` của riêng batch dự đoán đó thay vì `running_mean / running_var` đã học $\rightarrow$ **kết quả dự đoán bị sai lệch/nhiễu**.

### 10.2. Vì sao phải lưu `mean/std` và tên lớp cùng với trọng số?
- Để checkpoint **tự chứa (*self-contained*)**, có thể mang sang hệ thống khác chạy đúng mà không cần code gốc:
  - **`mean/std`:** đảm bảo bước chuẩn hóa đầu vào lúc suy luận **khớp 100% lúc train** (tránh *training–serving skew*).
  - **Tên lớp (`classes` đúng thứ tự):** model chỉ xuất ra số index (`0..9`); lưu kèm danh sách tên lớp giúp ánh xạ đúng nhãn khi dự đoán.

---

## Phụ lục: Các câu hỏi phụ hay gặp đã làm rõ trong lúc học

- **Tại sao dùng `mean/std` của ImageNet chứ không dùng của CIFAR-10?**  
  Vì đầu vào lúc dùng phải **cùng hệ quy chiếu** với lúc backbone được pre-train (đặc biệt với `conv` tầng đầu và `running_mean / running_var` của `BatchNorm`). Chỉ dùng `mean/std` của chính CIFAR-10 khi *train from scratch* hoặc fine-tune toàn mạng trên miền ảnh khác hẳn (X-quang, vệ tinh...).
- **Augmentation có tăng số lượng ảnh trong 1 epoch không?**  
  Trong PyTorch (`on-the-fly`), số ảnh mỗi epoch **không đổi** (`44,781`), nhưng mỗi epoch cùng 1 ảnh gốc được sinh biến thể mới $\rightarrow$ tăng **kích thước tập dữ liệu hiệu dụng** qua nhiều epoch.
- **Tại sao Augmentation chạy từng ảnh ở CPU, còn `Resize`/`Normalize` chạy theo batch ở GPU?**  
  `RandomHorizontalFlip` nếu truyền cả batch `(64, 3, 32, 32)` sẽ **tung đồng xu 1 lần cho cả 64 ảnh**. Còn `Resize(224)` + `Normalize` là tất định và làm dữ liệu phình to gấp **$7^2 \times 4 = 196\times$** (`3 KB` $\rightarrow$ `602 KB`/ảnh), nên đẩy tensor `uint8` `32×32` gọn nhẹ lên GPU trước rồi mới biến đổi song song.
- **Tại sao `val loss` tăng (`0.193 → 0.238`) mà `val acc` vẫn tăng (`93.16% → 93.60%`)?**  
  `Accuracy` chỉ đếm đúng/sai (ngưỡng cứng), còn `Cross-Entropy` phạt cực nặng những ca **đoán sai nhưng quá tự tin (*overconfident*)** (vd $p_{\text{đúng}}$ tụt từ `0.20` xuống `0.01` $\rightarrow$ $-\ln(0.01) \approx 4.6$).
