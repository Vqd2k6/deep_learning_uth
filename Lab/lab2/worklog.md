# Worklog & Decision Log — Lab 2 (Pre-trained Models & TensorBoard)

Tài liệu ghi lại quá trình xây dựng, phản hồi kiểm định, các thay đổi và quyết định kỹ thuật của **Lab 2** (từ lúc lập kế hoạch nhóm đến bản nộp chính `lab2_e2e_v2.ipynb` trong PR #11).

---

## 1. Dòng thời gian xây dựng (Build Timeline)

| Thời gian | Mốc công việc | Kết quả / Commit |
| :--- | :--- | :--- |
| `2026-12-28` | Phân tích lại đề bài gốc (`Slide/Chapter 3`, tr. 21–24), chỉ ra 6 bẫy kỹ thuật của slide ví dụ tr. 24 (`pretrained=True`, `requires_grad=False`, resize `32×32`, ImageNet mean/std, thiếu `eval`/TensorBoard, `BatchNorm`/`Dropout`). | Cập nhật `Lab/lab2/README.md` |
| `2026-12-29` | Thiết kế bảng phân công 7 thành viên (`T1–T7`) rút kinh nghiệm từ Lab 1 (mỗi người 1 file notebook riêng trong `submissions/`, nhánh chữ thường `lab2/`, mở PR). | Commit `3f81475` trên `main` |
| `2026-12-30` → `2027-01-01` | Các thành viên nộp bài `T1–T6`; hoàn thành `T7` (`t7_transforms_report_vqd2k6.ipynb`, `E0–E5`, `subset` `5k/1k/2k`, `8 ep`, `MPS`). | PR #6 (`T3`), PR #8 (`T1`), nhánh `T2–T6`, nhánh `lab2/t7-transforms-report-vqd2k6` (`ea3f2b2`) |
| `2027-01-01` (chiều) | Merge an toàn `T2–T7` vào `main`; chặn conflict từ `PR #5` (`T3` cũ) làm xóa `2,588` dòng ở `Lab/lab1/t6_norm_reg_hien.ipynb`. Tổng hợp `task.md` và `brief_report.md` (ghi nhận chênh lệch `BatchNorm2d` `.eval()` vs `.train()`). | Commit `76ad5a9` trên `origin/main` |
| `2027-01-01` (tối) | Hoàn thiện & chạy full pipeline `lab2_e2e.ipynb` trên `Tesla T4` (`44,781 train / 5,000 val / 10,000 test`, `5 ep`, đạt **`93.46%` test accuracy**). Thực hiện audit kỹ thuật (`review.md`) và tự vấn đáp 25 câu (`tu-van-dap-lab2.md`). | `outputs/full/`, `runs/full/` (`876 KB`) |
| `2027-01-01` (22:13) | Đẩy bản nháp `lab2_e2e_merged.ipynb` + `eda_visual.html` (`v1`, `11 MB`) lên nhánh `lab2/final-e2e-vqd2k6` để nhóm xem trước. | Draft PR #10 (`ad10678`) |
| `2027-01-02` (sáng) | Chốt bản chính **`lab2_e2e_v2.ipynb`** (`57` cells, tiếng Anh, nhúng ảnh TensorBoard UI, bỏ hết placeholder `…`); đưa toàn bộ `v2`, `eda_visual_v2.html`, `outputs/full/`, `scripts/`, `docs/`, `runs/` về repo; tổ chức lại `Lab/lab2/`. | PR #11 (`1f358b4`), đóng Draft PR #10 |

---

## 2. Nhật ký phản hồi & phát hiện (Feedback & Findings)

### Phản hồi từ quá trình làm nhóm (`T1–T7`)
- **Xung đột Git ở `PR #5` (`T3`):** nhánh `origin/lab2/t3-densenet-hiencutty-code` tách từ nền cũ trước `PR #7` nên gây conflict và xóa `2,588` dòng ở `Lab/lab1/t6_norm_reg_hien.ipynb`. → Chỉ lấy đúng 2 file Lab 2 (`600378f`) và đóng `PR #5`.
- **Chênh lệch `ResNet18 Freeze` giữa các thành viên (`~87%` vs `~80%`):** Kiểm tra code xác nhận **T1 (`86.98%`)**, **T3 (`86.96%`)**, **T5 (`86.98%`)** giữ backbone đóng băng ở `.eval()`, còn **T4 (`80.29%`)** và **T6 (`80.63%`)** gọi `model.train()` trên cả mô hình làm trôi `running_mean/var` của `BatchNorm2d`.
- **Trạng thái từng task:** **T2** chạy CPU (`32×32`, `Normalize(0.5)`, `SGD`) dừng ở `VGG16_Freeze Ep 1/5 Batch 1/782`; **T6** notebook nặng `9.33 MB` do nhúng ảnh output; **T7** chạy `subset` (`5k/1k/2k`, `8 ep`) và phát hiện viền đen ở `E4_aug_crop_flip`.

### Phản hồi từ review kỹ thuật `lab2_e2e` (`docs/review.md`) & tự vấn đáp (`docs/tu-van-dap-lab2.md`)
- **Cú pháp, lint, zero-comment:** `AST` hợp lệ, `ruff` (`F821, F841, F401`) đạt `0` lỗi, `0` comment/docstring.
- **Đối chiếu yêu cầu đề gốc (Slide Chapter 3, tr. 23):** Các mục nhóm mở rộng ở `T4–T7` (`MobileNetV2`, `ResNet50`, `Scratch`, `Full fine-tune`, `SGD/Dropout/weight_decay`, ablation `32×32/96×96/Norm(0.5)/ECE`) không bắt buộc trong Practice 2; `v2` đã phủ đủ 3 kiến trúc nêu đích danh (`ResNet18`, `VGG16`, `DenseNet121`), `Freeze` & `Partial fine-tune (layer4)`, `lr` & `batch_size`, và `TensorBoard`.
- **Rủi ro phản biện khi dùng bản E2E thay bài nhóm:** `lab2_e2e` có thêm các mục ngoài `T1–T7` (`Grad-CAM`, lọc near-duplicate cosine `> 0.90`, `transforms.v2` trên GPU, quy tắc chọn `margin=1.0`, khóa `test` 1 lần). Tự vấn đáp lần đầu đạt `147.0 / 250` (`58.8%`), cần ôn kỹ: `CE = ln(10)`, `VGG16` (`134.3M` params), `DenseNet121` chậm dù ít params, `BatchNorm` khi `Freeze`, `zero_grad`, `eval()` & nội dung checkpoint (`docs/tu-van-dap-lab2.md`).
- **Độ nhạy near-duplicate `test ↔ train`:** Ảnh giống nhau (`cosine > 0.90`) chiếm `2.27%` (`227/10,000`) và đúng `99.56%`; nếu tạm loại thì `test acc` giảm nhẹ `93.46% → 93.32%` (`-0.14%`, nằm trong KTC 95% `±0.48%`).
- **Lưu ý hiển thị & bảo trì đã ghi nhận trong `review.md`:** `test_confusion.png` làm tròn `0.5%` thành `0`; `checkpoint` tối thiểu chưa kèm `image_size`; hook `Grad-CAM` nên bọc `try/finally` nếu sau này chạy `densenet121`.

### Phản hồi trong quá trình đóng gói repo
- **Thiếu tài liệu `.md` & log TensorBoard:** Đã bổ sung `docs/lab2-flow-plan.md`, `docs/review.md`, `docs/tu-van-dap-lab2.md`, `scripts/build_eda_html_v2.py`, và copy local `runs/full/` (`876 KB`) + `runs/t7_*/` (`~2.5 MB`).
- **Checklist `README.md` chưa tick:** Đã cập nhật tick hoàn thành 7 bước trong `Lab/lab2/README.md` và đồng bộ trạng thái `Lab/lab2/task.md`.

---

## 3. Nhật ký thay đổi & Quyết định thiết kế (Changes & Decisions Log)

| Mã | Quyết định | Lý do | Kết quả / Áp dụng |
| :---: | :--- | :--- | :--- |
| **D1** | Tách file riêng `submissions/tX_*.ipynb` + nhánh chữ thường `lab2/` | Tránh lặp lại conflict JSON như Lab 1 (`fashion_mnist.ipynb`) và lỗi case-insensitive `Lab1/` vs `lab1/` | Áp dụng xuyên suốt `Lab/lab2/task.md` |
| **D2** | Chặn `PR #5`, chỉ cherry-pick 2 file Lab 2 của `T3` | Bảo vệ `Lab/lab1/t6_norm_reg_hien.ipynb` khỏi bị ghi đè (`-2,588` dòng) | Commit `600378f`, đóng `PR #5` |
| **D3** | Giữ kết quả `T7` ở `MODE="subset"` (`5k/1k/2k`, `8 ep`) | Đủ kiểm chứng rõ tác động `Resize`, `Normalize`, `Augmentation`; tránh chạy lại hàng giờ trên MPS | Ghi chú minh bạch trong `brief_report.md` & `task.md` |
| **D4** | Giữ nguyên nhánh `vqd2k6` ở `3f81475` | Tách biệt lịch sử task board cũ với nhánh bài nộp `lab2/t7-...` và `lab2/final-v2-...` | Đã kiểm chứng `git rev-parse vqd2k6` |
| **D5** | Chọn **`lab2_e2e_v2.ipynb`** làm bản nộp chính, giữ `submissions/t1..t7` làm minh chứng | `v2` đạt chuẩn báo cáo (`57` cells, `0` lỗi, `0` comment, `0` placeholder `…`, nhúng sẵn ảnh TensorBoard UI, `93.46%` test), đồng thời vẫn giữ nguyên đóng góp riêng của 7 thành viên | Chốt ở nhánh `lab2/final-v2-vqd2k6` (PR #11) |
| **D6** | Tạo nhánh mới `lab2/final-v2-vqd2k6` từ `main` & **Close Draft PR #10** | Không kéo theo `eda_visual.html` bản `v1` (`11 MB`) vào lịch sử `main` cùng với `v2` (`11 MB`) | PR #11 sạch, Draft PR #10 đã đóng |
| **D7** | Tổ chức lại `Lab/lab2/` (`docs/`, `scripts/`, `outputs/full/`, `outputs/members/`, `submissions/`) và xóa `pretrained_models.py` (`0 byte`) | Tách bạch bản chính `v2`, báo cáo/tài liệu, script và minh chứng thành viên; khớp đường dẫn tương đối của `v2` | Commit `1f358b4` |
| **D8** | Không commit `final_model.pth` (`43 MB`), `states/` (`64 MB`), `data/`, hoặc event files thô trong `runs/` | Giữ repo nhẹ, tuân thủ `.gitignore`; giữ bản local tại `Lab/lab2/runs/` để mở TensorBoard | Đã kiểm tra `git diff --cached` sạch |

---

## 4. Việc còn mở trước khi nộp cuối
- [ ] Review & merge **PR #11** (`lab2/final-v2-vqd2k6` → `main`).
- [ ] Xác nhận có cần Cao Hoàng Long (**T2**) chạy bổ sung `VGG16_Freeze` trên Colab GPU không (hiện bản chính `v2` đã có số liệu đối chiếu `VGG16 Freeze`: `85.56%` val, `~259 s/ep` trên `Tesla T4`).
- [ ] Cân nhắc có cần cập nhật tên tham chiếu trong `docs/review.md` / `docs/tu-van-dap-lab2.md` (hiện giữ nguyên văn bản gốc thời điểm `v1`).
- [ ] Ôn nhanh các mục điểm thấp trong `docs/tu-van-dap-lab2.md` trước buổi bảo vệ / phản biện.
