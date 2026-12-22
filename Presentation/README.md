# 🎤 Presentation — Vision Transformer (ViT)

> **Chủ đề thuyết trình**: **Vision Transformer (ViT)** — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*  
> **Lớp học phần**: `[HKI2627] - [012012710504] - Học sâu - CNS_CS1`  
> **GVHD**: TS. Nguyễn Thị Khánh Tiên  
> **Nhóm thực hiện**: Nhóm 09 (7 thành viên) — UTH

---

## 📂 Cấu trúc thư mục `Presentation/`

```text
Presentation/
├── slides/                 # File slide thuyết trình chính thức (.pptx, .pdf, Canva/Beamer)
├── figures/                # Hình minh họa kiến trúc ViT, sơ đồ Patch Embedding, Attention Maps
└── references/             # Bài báo khoa học gốc & ghi chú tổng hợp tài liệu
```

---

## 🗺️ Đề cương nội dung thuyết trình (Gợi ý chia cho 7 thành viên)

| Phần | Chủ đề | Nội dung trọng tâm | Người phụ trách |
| :---: | :--- | :--- | :--- |
| **1** | **Giới thiệu & Động lực** | Sự thống trị của CNN trong Computer Vision, thành công của Transformer trong NLP và câu hỏi: *Liệu có thể bỏ hoàn toàn phép tích chập?* | Thành viên 1 |
| **2** | **Tổng quan kiến trúc ViT & Patch Embedding** | Cách biến bức ảnh 2D thành chuỗi các *Image Patches* (16×16 words) và phép chiếu tuyến tính (*Linear Projection*). | Thành viên 2 |
| **3** | **`[CLS]` Token & Positional Embedding** | Vai trò của token phân loại `[CLS]` (kế thừa từ BERT) và cách mã hóa thông tin vị trí không gian 1D/2D trong ViT. | Thành viên 3 |
| **4** | **Khối Transformer Encoder & Self-Attention** | Cơ chế *Scaled Dot-Product Attention*, *Multi-Head Self-Attention (MSA)*, *Pre-LayerNorm*, *MLP (GELU)* và kết nối tắt (*Residual*). | Thành viên 4 |
| **5** | **So sánh bản chất: ViT vs. CNN** | Khái niệm *Inductive Bias* (tính cục bộ & bất biến tịnh tiến của CNN vs. tầm nhìn toàn cục từ tầng đầu của ViT) và sự phụ thuộc vào quy mô dữ liệu. | Thành viên 5 |
| **6** | **Thực nghiệm & Trực quan hóa Attention** | Kết quả thực nghiệm của nhóm trên Tiny ImageNet / CIFAR-100 (so sánh ViT vs. CNN cùng số lượng tham số) & trình diễn *Attention Rollout*. | Thành viên 6 |
| **7** | **Các hướng phát triển sau ViT & Tổng kết** | Giới thiệu nhanh các cải tiến khắc phục điểm yếu của ViT (như *DeiT* cho dữ liệu nhỏ, *Swin Transformer* phân cấp) & Q&A. | Thành viên 7 |

---

## 📚 Tài liệu tham khảo cốt lõi
1. **Bài báo gốc ViT**: Dosovitskiy et al. (2021), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021. ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929))
2. **Bài báo gốc Transformer**: Vaswani et al. (2017), *"Attention Is All You Need"*, NeurIPS 2017. ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
3. **Attention Rollout**: Abnar & Zuidema (2020), *"Quantifying Attention Flow in Transformers"*, ACL 2020. ([arXiv:2005.00928](https://arxiv.org/abs/2005.00928))
4. **DeiT (Huấn luyện hiệu quả dữ liệu)**: Touvron et al. (2021), *"Training data-efficient image transformers & distillation through attention"*, ICML 2021. ([arXiv:2012.12877](https://arxiv.org/abs/2012.12877))
