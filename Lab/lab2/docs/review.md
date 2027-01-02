# Đánh giá kỹ thuật & Kết quả thực chạy — `Lab2_E2E/lab2_e2e.ipynb`

> **Chế độ**: **Chỉ đọc & ghi nhận tại `review.md`** — không chỉnh sửa `lab2_e2e.ipynb` hay `results.json`. Các sửa đổi Markdown nằm ở `lab2_e2e_v1.ipynb`.  
> **Cơ sở kiểm tra**: Đọc `61` cells (`653` dòng code), `AST`, `ruff` (`F821, F841, F401`), zero-comment, test hook `Grad-CAM` (CPU), đối chiếu [`notes/lab2-flow-plan.md`](../notes/lab2-flow-plan.md), đọc toàn bộ output `Tesla T4` (`28` code cell đã chạy), kiểm tra trực quan `5` ảnh PNG (`curves.png`, `val_confusion.png`, `val_worst_errors.png`, `val_gradcam.png`, `test_confusion.png`) và chạy audit chỉ đọc độ nhạy `test ↔ train`.

---

## 1. Kết luận tổng quan

Notebook **đạt chất lượng rất tốt** cả về kỹ thuật lẫn kỷ luật ML (`~8/10` về Markdown tự chứa cho DS đọc nhanh; code sạch, tái lập tốt). Các nhận xét tiền-kiểm tra đều đã được **kiểm chứng lại bằng kết quả chạy thật** — mục 3 ghi rõ **điểm nào đúng thực tế, điểm nào không xảy ra ở lượt chạy này**.

| Hạng mục kiểm tra | Kết quả | Ghi chú |
| :--- | :---: | :--- |
| Cú pháp Python (`AST`) | Đạt | `653` dòng code hợp lệ |
| `ruff` (`F821, F841, F401`) | Đạt | `0` lỗi biến chưa định nghĩa, biến thừa, import thừa |
| Zero-comment / docstring | Đạt | `0` comment/docstring (`4` ký tự `#` duy nhất là mã màu hex biểu đồ) |
| Chống rò rỉ `test` | Đạt | Chỉ load `train` tới mục 9; có guard `RuntimeError` nếu đổi model sau khi đã mở `test` |
| Xử lý near-duplicate `train ↔ val` | Đạt | Loại đúng `219` ảnh `train` (`cosine > 0.90`), còn `44,781` train / `5,000` val |
| Chế độ `BatchNorm` khi Freeze | Đạt | Cell 26 xác nhận `loss: [2.616, 2.044, 1.647]`, `changed == {"fc"}` |
| Save/Load & inference demo | Đạt | `final_model.pth` `42.7 MiB`, `max_logit_diff = 0.0`, dự đoán demo `horse 99.7%` |
| TensorBoard (`runs/full/`) | Đạt | Đủ `11` thư mục (`1..9` mỗi lượt `5` scalars + `1` ảnh; `analysis` `2` figures; `graph=True`) |
| Test hook `Grad-CAM` | Đạt *(có lưu ý)* | Chạy sạch trên cả `resnet18`, `vgg16`, `densenet121`; xem lưu ý `densenet121` ở mục 4 |

---

## 2. Kết quả thực chạy & đối chiếu giả thuyết (kiểm chứng từ output + ảnh PNG)

**Môi trường**: `Tesla T4`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `44,781 train / 5,000 val / 10,000 test`, `5 epochs`, `seed=42`.

### 2.1. Nhận xét theo 4 trục thực nghiệm (`curves.png`, Cell 21, 28, 33, 59)

| Trục | Kết quả chính (số thật) | Ý nghĩa kỹ thuật |
| :--- | :--- | :--- |
| **Kiến trúc (Freeze)** | `DenseNet121`: **`90.48%`** (`147.9 s/ep`, `6.96M`) > `ResNet18`: `87.88%` (`42.2 s/ep`, `11.18M`) > `VGG16`: `85.56%` (`258.8 s/ep`, `134.30M`) | **`DenseNet121` ít tham số hơn `ResNet18` `37.7%` nhưng chậm hơn `3.5×` theo `s/epoch`** (theo tốc độ warm-up `3.01` vs `1.29 ms/img` thì chỉ `2.3×`). Nguyên nhân chưa được đo; phép nối đặc trưng dày đặc tốn băng thông bộ nhớ chỉ là một khả năng. **`VGG16`** nặng `12×`, chậm `6.1×` (`4.72 ms/img`), `train 89.94%` vs `val 85.56%` (gap `4.38%` overfitting rõ hơn hai mạng kia). |
| **Phần được học** | `4_resnet18_layer4`: **`93.60%`** (`57.8 s/ep`, `8.40M` trainable) vs `1_resnet18_freeze`: `87.88%` (`42.2 s/ep`, `5,130` trainable) | Tăng **`+5.72%`** `val acc`, nhưng `train acc` đạt **`99.86%`** (`train loss = 0.0087`) và **`val loss` tăng ngược từ ep 2 (`0.193`) lên ep 5 (`0.238`)** → dấu hiệu overfitting rõ. Mức `+5.72%` lẫn cả tác động của `lr` (`1e-3 → 1e-4`); so với `5_lr_1e-4` (cùng `lr`, chỉ học head, `85.84%`) thì riêng việc mở `layer4` tăng **`+7.76%`**. |
| **Learning rate** | `1e-3`: **`87.88%`** (`0.3499`) \| `1e-4`: `85.84%` (`0.4408`) \| `1e-2`: `86.06%` (`0.4867`) | `1e-4` **chưa hội tụ** (loss giảm đều `0.824 → 0.441` vẫn còn đi xuống ở ep 5); `1e-2` **dao động bất ổn** (`val loss` vọt lên `0.631`, `val acc` rơi về `83.02%` ở ep 4 trước khi bật lại ở ep 5). |
| **Batch size** | `32`: `88.10%` (`46.3 s/ep`) \| `64`: `87.88%` (`42.2 s/ep`) \| `128`: `87.98%` (`44.2 s/ep`) | Chênh tối đa chỉ **`0.22%`**, nhỏ hơn sai số chuẩn (`~0.46%` trên `n_val = 5,000`) → chưa có khác biệt thống kê. |
| **Lượt 9 cải tiến** | `9_improvement` (`4_resnet18_layer4` + `HFlip`): **`val 94.16%`** (`Macro F1 0.9417`, `ep 4`, `58.1 s/ep`) → **`test 93.46% ± 0.48%`** (`Macro F1 0.9346`, `test loss 0.2061`) | So với `4_resnet18_layer4`: `val acc` **`+0.56%`**, `val loss` giảm **`0.2383 → 0.1991` (`-16.5%`)**, `train acc` giảm `99.86% → 98.51%`, `train–val gap` thu hẹp `6.26% → 4.35%`. Mức `+0.56%` **chưa chắc chắn**: trên cùng `5,000` ảnh `val`, lượt 9 sửa đúng `117` ảnh nhưng làm sai thêm `89` ảnh (McNemar `p ≈ 0.06`), và mới chạy 1 `seed`. |

### 2.2. Đối chiếu giả thuyết & kiểm tra ảnh trực quan

- **Giả thuyết 1 (*dựa vào nền trời/biển cho `airplane`, `ship`, `bird`*) — CHƯA THẤY BẰNG CHỨNG trên `4_resnet18_layer4` (`val_gradcam.png`)**; mới xem `6` ảnh đoán đúng nên chưa đủ để bác bỏ:
  - Hàng trên (6 ảnh đoán đúng): vùng sáng Grad-CAM tập trung thẳng vào **thân/cánh máy bay** (cả trên nền trời sáng lẫn nền đen), **thân tàu**, và **đầu/thân chim** — không bám nền.
  - Hàng dưới (6 lỗi tự tin nhất): `cat → dog`, `dog → cat`, `deer → horse`, `bird → cat` vẫn định vị đúng con vật (lỗi do ảnh `32×32` mờ/tư thế khó). Hai lỗi hình thái đặc trưng: `airplane → deer` (tiêm kích nhìn từ trên giống đầu hươu có gạc), `airplane → ship` (mũi máy bay chở khách nhìn gần giống mũi tàu sọc đỏ).
- **Giả thuyết 2 (`cat ↔ dog` nhầm nhiều nhất) — ĐÚNG (`val_confusion.png`, Cell 40, `val_worst_errors.png`)**:
  - `cat` (`F1 = 0.864`) và `dog` (`F1 = 0.884`) thấp nhất; nhầm hai chiều **`14.8%`** (`cat → dog 6.4%`, `dog → cat 8.4%` trên `val`; `9%` / `6%` trên `test` `9_improvement`). Cặp đứng thứ 2 chỉ `4.6%` (`bird / cat`).
  - Trong `16` lỗi tự tin nhất (`val_worst_errors.png`), **`6/16` lỗi là `cat ↔ dog`**.
- **Giả thuyết 3 (`automobile`, `truck` F1 cao hơn động vật) — ĐÚNG ở mức nhóm, CÓ ngoại lệ (`Cell 40 & 42`)**:
  - Nhóm `phương tiện` (`2,000` ảnh) đạt **`96.55%`** vs `động vật` (`3,000` ảnh) **`91.63%`** (**`+4.92%`**).
  - Tuy nhiên `frog` đạt `F1 = 0.970`, gần bằng `automobile/ship/truck` (`0.972`) và cao hơn `airplane` (`0.945`).
  - Trên `test` (`9_improvement`): F1 từng lớp là `ship 0.966`, `frog 0.963`, `airplane 0.960`, `automobile 0.960`, `horse 0.958`, `truck 0.954`, `deer 0.921`, `bird 0.913`, `dog 0.889`, `cat 0.862`. Cặp `truck → automobile` tăng từ `2%` (`val`) lên `5%` (`test`).
- **Phát hiện thêm từ nhóm độ sáng (Cell 42)**:
  - `ảnh tối (1,667)`: **`92.68%`** < `ảnh vừa (1,666)`: **`93.70%`** < `ảnh sáng (1,667)`: **`94.42%`** (chênh **`1.74%`** từ tối sang sáng) → chênh lệch ở mức ranh giới (`z ≈ 2.05`), trong đó khoảng `0.3%` là do tỷ lệ lớp khác nhau giữa các nhóm. `ColorJitter` chỉ là ý để thử, chưa phải kết luận.

### 2.3. Hai phát hiện mới rất đáng đưa vào báo cáo (sau khi chạy xong)

1. **Model quá tự tin (`overconfident`) nhưng ở mức nhẹ**:
   - Cả `4_resnet18_layer4` lẫn `9_improvement` đều đạt **`val_loss` thấp nhất ở epoch 2** (`0.193` và `0.181`), nhưng **`val_acc` cao nhất ở epoch 5 / 4** (`93.60%` và `94.16%`).
   - Đo trực tiếp trên `val`: ECE (`15` bins) là **`3.3%`** ở `4_resnet18_layer4` và **`2.1%`** ở `9_improvement`.
   - `val_worst_errors.png` có `16/16` ảnh sai với độ tự tin `100%`, nhưng hình này cố ý chọn `16` lỗi tự tin nhất trong `320` lỗi nên không dùng làm bằng chứng được. Chỉ `31/320` lỗi có độ tự tin trên `99.5%`.
   - Chưa chứng minh được nguyên nhân là chọn checkpoint theo `val_acc`, vì trọng số epoch 2 không được lưu. Vẫn có thể nêu khi bàn về *calibration* / *early stopping theo `val_loss`*.
2. **Đo độ nhạy `test ↔ train` near-duplicate (chạy chỉ đọc sau khi khóa model, `seed=42`)**:
   - Đối chiếu `10,000` ảnh `test` với `44,781` ảnh `train` sạch *(đã khớp `assert` thứ tự nhãn với `results.json["test"]["targets"]`)*:

| Ngưỡng cosine | Số ảnh `test` giống `train` | Acc toàn bộ (`10k`) | Acc ảnh trùng (`hit`) | Acc sau khi tạm loại (`clean`) | Độ lệch (`clean - all`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `> 0.90` | `227` (`2.27%`) | `93.46%` | **`99.56%`** (`226/227`) | `93.32%` | **`-0.14%`** |
| `> 0.95` | `70` (`0.70%`) | `93.46%` | **`100.00%`** | `93.41%` | `-0.05%` |
| `> 0.98` | `8` (`0.08%`) | `93.46%` | **`100.00%`** | `93.45%` | `-0.01%` |

   - **Kết luận**: Ảnh trùng gần giữa `test` và `train` **thực sự dễ hơn hẳn** (`99.56%–100.00%` so với `93.32%`), xác nhận đúng hạn chế đã cảnh báo ở Cell 60; nhưng vì chỉ chiếm `2.27%`, độ thổi phồng tổng thể chỉ **`+0.14%`**, nhỏ hơn biên KTC 95% (`±0.48%`). *(Chỉ báo cáo độ nhạy — không dùng để chọn lại model.)*

---

## 3. Rà lại các cảnh báo trước đó (cái nào cần sửa, cái nào không)

> **Các vá code ở mục 3 và 4 để dành cho lần chạy lại (v2 trở đi), không áp dụng ở `lab2_e2e_v1.ipynb`**, vì output đang có là của code hiện tại.

| Điểm review trước chạy | Thực tế sau khi chạy `full` | Đề xuất |
| :--- | :--- | :--- |
| **`USE_DRIVE = False` + zip cuối** (Cell 3, 59) | Lượt chạy đã hoàn tất & đã tải `lab2_e2e_results.zip` về an toàn; tuy nhiên vẫn là rủi ro nếu chạy lại phiên dài trên Colab | Khi chạy lại: chuyển `True` |
| **Chưa lưu `split` hash** (Cell 12) | Vẫn thiếu so với `notes/lab2-flow-plan.md` mục 1 (`train_idx`/`val_idx`). Tuy vậy split dựng lại được từ `seed=42`: ra đúng `44,781` ảnh và khớp `val acc 93.60%`, `val loss 0.2383` của lượt 4 | Không cần cho lượt này; thêm khi chạy lại |
| **`checkpoint` thiếu `image_size` & `predict_image()` bám global `prepare`** (Cell 54, 56) | Đúng thực tế (`final_model.pth` chỉ có `arch, classes, mean, std, state_dict`) | Khi chạy lại, nếu muốn file `.pth` tự chứa |
| **`handle.remove()` không nằm trong `try/finally` + lưu ý `densenet121` in-place ReLU** (Cell 46) | Chạy thật không lỗi vì `best_name` là `resnet18`; vẫn nên bọc `try/finally` phòng lỗi nếu sau này chọn `densenet121` | Khi chạy lại, không gấp |
| **`test_confusion.png` hiển thị số `0`** (Cell 39) | **Phát hiện mới từ ảnh thật**: `airplane → deer`, `automobile → ship`, `ship → truck` in số `0` do điều kiện `if value >= 0.5: f"{value:.0f}"` (`0.5%` = `5/1,000` ảnh, Python làm tròn về số chẵn thành `0`) — dễ gây hiểu nhầm `0` mẫu | Đã chú thích ở Cell 50 của v1; khi chạy lại thì in `<1` |
| **`choose(..., margin=1.0)` ưu tiên `total_params`** (Cell 36) | **Không kích hoạt** ở lượt này vì `4_resnet18_layer4` (`93.60%`) hơn `3_densenet121_freeze` (`90.48%`) tới `3.12%` (`> 1.0%`) | Chỉ cần ghi chú 1 câu trong Markdown Cell 35 |
| **`curves.png` dùng `sharey="row"`** (Cell 34) | **Không bị ép dẹt** trong ảnh thật (`val_loss` nằm gọn `0.19–0.83`, cả 4 cột đều rất dễ đọc) | **Không cần sửa** |
| **`FutureWarning: torch.jit.trace` ở Cell 21** | Cảnh báo vô hại từ `writer.add_graph` trên PyTorch `2.14.1+cu130` | **Không cần sửa** |
| **Ghi chú `USE_DRIVE` / zip sau `9_improvement`** | Ở `4_resnet18_layer4` + `9_improvement` (`resnet18`), `final_model.pth` chỉ `42.7 MiB` nên tải rất nhanh (không gặp kịch bản `vgg16` `528 MiB`) | Thông tin tham khảo |

---

## 4. Gợi ý snippet vá code *(nếu bạn quyết định tự sửa; tuân thủ zero-comment)*

**Cell 12 — lưu hash của split vào `results.json`:**
```python
results["split"] = {
    "train_hash": hashlib.sha256(np.sort(train_idx).tobytes()).hexdigest(),
    "val_hash": hashlib.sha256(np.sort(val_idx).tobytes()).hexdigest(),
    "n_train": int(len(train_idx)),
    "n_val": int(len(val_idx)),
    "dropped_dups": int(duplicated.sum()),
}
save_results()
```

**Cell 39 — tránh in số `0` gây hiểu nhầm trên confusion matrix:**
```python
if value >= 0.5:
    label = f"{value:.0f}" if value >= 1.0 else "<1"
    ax.text(column, row, label, ha="center", va="center", color="white" if value > 45 else "#191919")
```

**Cell 46 — đảm bảo gỡ hook an toàn trong `grad_cam`:**
*(Lưu ý riêng với `densenet121`: `features` trả tensor trước ReLU (`pre_min = -11.15`, `_version = 0`) rồi bị `F.relu(features, inplace=True)` sửa tại chỗ (`post_min = 0.0`, `_version = 1`), nên không được `.clone()` bên trong hook vì sẽ đứt đồ thị `autograd.grad`.)*
```python
def grad_cam(model, arch, batch):
    kept = {}
    layer = model.get_submodule(ARCHS[arch]["cam"])
    handle = layer.register_forward_hook(lambda module, args, output: kept.update(maps=output))
    try:
        logits = model(prepare(batch.to(DEVICE)).requires_grad_(True))
    finally:
        handle.remove()
    grads = torch.autograd.grad(logits.max(dim=1).values.sum(), kept["maps"])[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    maps = (weights * kept["maps"]).sum(dim=1, keepdim=True).relu()
    maps = maps / maps.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return F.interpolate(maps, size=(32, 32), mode="bilinear").squeeze(1).detach().cpu().numpy()
```

**Cell 54 & 56 — đóng gói `image_size` và làm `predict_image()` tự chứa:**
```python
torch.save({
    "arch": final_arch,
    "classes": CLASSES,
    "mean": MEAN,
    "std": STD,
    "image_size": 224,
    "state_dict": {key: value.cpu() for key, value in final_model.state_dict().items()},
}, checkpoint_path)
```

```python
infer_prepare = v2.Compose([
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize(checkpoint["image_size"], antialias=True),
    v2.Normalize(checkpoint["mean"], checkpoint["std"]),
])
```
*(Đổi `prepare(batch)` → `infer_prepare(batch)` trong `predict_image()`. Ghi thẳng `224` vì `SIZE` trong notebook đã chạy không có khóa `image_size`, dùng `SIZE["image_size"]` sẽ báo `KeyError`.)*

---

## 5. Đánh giá phần Markdown (góc nhìn Data Scientist: **~8/10**)

**Kết luận**: **Không cần viết lại.** Văn phong hiện tại tinh gọn, giọng kỹ thuật sạch, tập trung giải thích *lý do* thay vì kể lể code. Một DS đọc qua vẫn nắm được toàn bộ quy trình E2E.

### 5 bổ sung nhỏ *(1–2 câu mỗi chỗ)* để DS đọc 1 lần không phải hỏi lại

| # | Vị trí | Nội dung cần thêm |
| :-: | :--- | :--- |
| 1 | **Cell 13 & 47** | Tự chứa tham chiếu `T7`: mở ngoặc tóm tắt *(`T7: ResNet18 Freeze, 5k/1k/2k, 224 hơn 32 khoảng 23.40%, ImageNet hơn (0.5) 3.55%, HFlip đạt val cao nhất 86.80% vs 85.60%`)*. |
| 2 | **Cell 1 & 11** | Cell 11 ghi rõ *"mean-centered cosine"* (khử lệch sáng, tương đương tương quan Pearson giữa vector RGB `3072`-dim) và lý do chấp nhận mất `219` ảnh ở `0.90`. Cell 1 (hoặc 30) tóm tắt 1 dòng **công thức train chung** (`CrossEntropyLoss`, `Adam`, `5 epochs`, `seed=42`). |
| 3 | **Cell 23 & 35** | Cell 23 thêm 1 ý: với `vgg16` Freeze, `Dropout(0.5)` ở `classifier.2/5` cũng tự động tắt vì nằm ngoài `paths`. Cell 35 nói rõ `choose(..., margin=1.0)` ưu tiên `total_params` nhỏ nhất nên nếu chênh `≤ 1%` cần đối chiếu thêm `giây/epoch` (do `DenseNet121` ít tham số hơn nhưng chậm hơn `ResNet18`). |
| 4 | **Cell 50 & 55** | Cell 50 ghi rõ `± 1.96 × error` là **khoảng tin cậy 95%** cho `test accuracy` (`±0.48%` thực tế trên `10k` ảnh). Cell 55 giải thích việc ép ảnh bất kỳ về `32×32` rồi phóng `224×224` là chấp nhận mất chi tiết để khớp phân phối `CIFAR-10` (**`domain gap`** nếu dùng ảnh chụp thực tế). |
| 5 | **Cell 10, 37, 47, 60** | Điền đầy đủ các chỗ `…` bằng số liệu ở mục 2 (đối chiếu giả thuyết, nhận xét 4 trục, nêu rõ vì sao chọn `CHANGE = {"augment": "flip"}` trên `4_resnet18_layer4` để giảm overfitting, kết luận cuối + lưu ý `val_loss` chạm đáy ep 2 và kết quả audit `test ↔ train` `-0.14%`). |

> *(Ghi chú nhỏ: Cell 0 trỏ `notes/lab2-flow-plan.md` — nếu gửi notebook lẻ ra ngoài repo thì người đọc không mở được file đó; để học cá nhân trong repo thì ổn. Ngoài ra lưu ý khi sửa code cell trong notebook đã chạy: các output cũ được giữ nguyên, chỉ nên chú thích ngắn là bản vá tĩnh sau lượt T4 nếu không chạy lại.)*

---

## 6. Checklist tự hoàn thiện của bạn

- [x] Đã tải `/content/lab2_e2e_results.zip`, giải nén sạch vào `Lab2_E2E/outputs/full/` và `Lab2_E2E/runs/full/` (CRC OK, `11` thư mục TensorBoard, `final_model.pth` `42.7 MiB`).
- [x] Đã lưu `Lab2_E2E/lab2_e2e.ipynb` (`28` code cell có output) và tạo bản sao `lab2_e2e_v1.ipynb` để chỉnh tiếp.
- [ ] Ngắt & xóa runtime Colab (nếu chưa tắt) để không tốn quota GPU T4.
- [ ] Xem lại `tensorboard --logdir /Users/vqd2k6/Desktop/DeepLearning/Lab2_E2E/runs/full`.
- [ ] Điền các chỗ `…` ở Cell 10, 37, 47, 60 và bổ sung 5 ghi chú Markdown (mục 5) nếu thấy hợp lý.
- [ ] Quyết định áp dụng các vá nhỏ ở mục 4 (ưu tiên: `split` hash, `<1` trên confusion matrix, `try/finally` trong `grad_cam`, `image_size` + `infer_prepare`).
- [ ] Tổng hợp sang `Lab2_E2E/report.md` (giữ kết quả T7 ở bảng riêng) và xóa `lab2_e2e_results.zip` (`101 MB`) khi không cần giữ bản nén nữa.
