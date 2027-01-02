# Submissions — Bài nộp riêng của 7 thành viên (Lab 2)

Thư mục này lưu giữ toàn bộ notebook thực nghiệm riêng của **T1–T7** (làm minh chứng đóng góp từng thành viên và tài liệu tham chiếu khi phản biện). **Bản nộp chính tổng hợp** của Lab 2 nằm tại [`../lab2_e2e_v2.ipynb`](../lab2_e2e_v2.ipynb) (`93.46% test accuracy`).

## Danh sách bài nộp

| Mã | Notebook | Chủ đề | Thiết bị & dữ liệu | Kết quả chính | Trạng thái |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **T1** | [`t1_baseline_thuan31122026.ipynb`](./t1_baseline_thuan31122026.ipynb) | Baseline `ResNet18` Freeze & kiểm chứng | `Quadro T1000`, `50k/10k` | `86.98%` *(Macro F1 `0.8699`)* | Đã merge |
| **T2** | [`t2_Pre-trained_Cao Long.ipynb`](./t2_Pre-trained_Cao%20Long.ipynb) | Họ `VGG16` vs `ResNet18` | `CPU`, `50k/10k` | `ResNet18` Ep 5 `45.48%`; `VGG16` dừng ở `Ep 1 Batch 1` | Chưa hoàn tất *(CPU)* |
| **T3** | [`t3_densenet_hiencutty-code.ipynb`](./t3_densenet_hiencutty-code.ipynb) | Họ `DenseNet121` Freeze / Finetune `denseblock4` | `MPS`, `50k/10k` | Freeze `89.54%` · FT `92.88%` | Đã merge |
| **T4** | [`t4_mobilenet_resnet50_tiendung246206.ipynb`](./t4_mobilenet_resnet50_tiendung246206.ipynb) | Nhẹ vs Sâu (`MobileNetV2` & `ResNet50`) | `RTX 3050`, `50k/10k` | `MNv2 77.60%` · `R18 80.29%` · `R50 81.91%` | Đã merge |
| **T5** | [`t5_finetune_strategy_thuhang.ipynb`](./t5_finetune_strategy_thuhang.ipynb) | Chiến lược Transfer Learning (`Scratch` / `Freeze` / `Partial` / `Full`) | `Tesla T4`, `50k/10k` | `81.04%` / `86.98%` / `91.00%` / **`94.20%`** | Đã merge |
| **T6** | [`t6_hyperparam_reg_AnhKhoa.ipynb`](./t6_hyperparam_reg_AnhKhoa.ipynb) | Hyperparameters & Regularization (`lr`, `batch`, `SGD`, `Dropout`, `wd`) | `Tesla T4`, `50k/10k` | `Base 80.63%` · `BS 32 80.87%` | Đã merge |
| **T7** | [`t7_transforms_report_vqd2k6.ipynb`](./t7_transforms_report_vqd2k6.ipynb) | Transforms / Preprocessing (`E0–E5`) & Brief Report | `MPS`, `5k/1k/2k` (`subset`) | `E0 84.50%` · `E3 HFlip` Val `86.80%` | Đã merge |

## Tài liệu liên quan
- Báo cáo tổng hợp: [`../brief_report.md`](../brief_report.md)
- Phân công chi tiết: [`../docs/task.md`](../docs/task.md)
- Báo cáo T6: [`../docs/t6_report.md`](../docs/t6_report.md)
- Ảnh biểu đồ & JSON thành viên: [`../outputs/members/`](../outputs/members/)

> **Lưu ý:** Giữa `T1/T3/T5` (`~87%`) và `T4/T6` (`~80%`) ở cùng `ResNet18 Freeze`, chênh lệch chủ yếu đến từ việc giữ backbone đóng băng ở `.eval()` hay gọi `.train()` toàn mạng (làm trôi `running_mean/var` của `BatchNorm2d`). Xem phân tích chi tiết trong [`../brief_report.md`](../brief_report.md).
