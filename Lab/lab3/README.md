# 🧪 Lab 3 (Practice 3): Get Started with Hugging Face

> **Nguồn đề bài**: `Slide/Chapter 4 - FINE-TUNE MODELS AND TRAINING ALGORITHMS.pdf` — Trang 25

![Đề bài Lab 3 - Practice 3: Get Started with Hugging Face](./problem.jpg)

Bài thực hành gồm **2 bài tập nhỏ** tương ứng với 2 thư mục con:
- [`exercise1_sentiment/`](./exercise1_sentiment/) — Phân tích cảm xúc với mô hình Pre-trained trên Hugging Face Hub.
- [`exercise2_finetuning/`](./exercise2_finetuning/) — Fine-tune mô hình Pre-trained cho bài toán phân loại văn bản nhị phân (*Binary Text Classification*).

---

## 📝 Exercise 1: Sentiment Analysis with Hugging Face
**Thư mục làm bài**: `Lab/lab3/exercise1_sentiment/`

### Các bước thực hiện:
- [ ] **1. Cài đặt thư viện**: Đảm bảo đã cài đặt thư viện `transformers` (cùng backend `torch`).
- [ ] **2. Tải mô hình phân tích cảm xúc từ Hugging Face Hub**:
  - Tìm hiểu 2 cách tiếp cận trong Hugging Face:
    - Cách nhanh dùng `pipeline("sentiment-analysis")`.
    - Cách tường minh dùng `AutoTokenizer` và `AutoModelForSequenceClassification` (rất nên làm cách này để thực hành rõ bước 3 & 4!).
- [ ] **3. Tokenize câu văn mẫu (Tokenize a sample sentence)**:
  - Chuẩn bị một hoặc vài câu tiếng Anh mẫu.
  - Đưa qua `tokenizer(..., return_tensors="pt", padding=True, truncation=True)` và quan sát `input_ids`, `attention_mask`.
- [ ] **4. Thực hiện dự đoán cảm xúc (Perform sentiment analysis)**:
  - Đưa tensor đầu vào qua mô hình để lấy `logits`.
  - Áp dụng hàm `softmax` để đổi sang xác suất và ánh xạ chỉ số lớp qua `model.config.id2label` (ví dụ `POSITIVE` / `NEGATIVE`).

---

## 📝 Exercise 2: Finetuning a Pretrained Model for Binary Text Classification
**Thư mục làm bài**: `Lab/lab3/exercise2_finetuning/`

### Các bước thực hiện:
- [ ] **1. Cài đặt bộ thư viện Hugging Face**:
  - Cần có `transformers`, `datasets`, `evaluate` (và `accelerate` để hỗ trợ `Trainer`).
- [ ] **2. Tải tập dữ liệu phân loại văn bản nhị phân (Binary Text Classification)**:
  - Dùng `datasets.load_dataset(...)` (ví dụ tập `imdb`, `rotten_tomatoes`, hoặc `glue`/`sst2`).
  - *Mẹo khi chạy thử trên máy cá nhân*: Có thể dùng `.shuffle(seed=42).select(range(...))` để lấy một tập con nhỏ kiểm thử luồng huấn luyện trước khi chạy tập lớn.
- [ ] **3. Tải Pretrained Model & Tokenizer**:
  - Chọn một mô hình gọn nhẹ như `distilbert-base-uncased` hoặc `bert-base-uncased`.
  - Tải bằng `AutoTokenizer.from_pretrained(...)` và `AutoModelForSequenceClassification.from_pretrained(..., num_labels=2)`.
- [ ] **4. Tiền xử lý tập dữ liệu (Preprocess dataset)**:
  - Viết hàm tokenize và áp dụng lên toàn bộ dataset bằng `dataset.map(tokenize_function, batched=True)`.
  - Khởi tạo `DataCollatorWithPadding(tokenizer=tokenizer)` để tự động pad động theo từng batch.
- [ ] **5. Định nghĩa tham số huấn luyện (`TrainingArguments`)**:
  - Cấu hình `output_dir`, `learning_rate`, `per_device_train_batch_size`, `per_device_eval_batch_size`, `num_train_epochs`, `weight_decay`, `eval_strategy="epoch"`, `save_strategy="epoch"`,...
- [ ] **6. Khởi tạo `Trainer` và tiến hành Fine-tune**:
  - Viết hàm `compute_metrics(eval_pred)` sử dụng `evaluate.load("accuracy")` (có thể thêm `f1`).
  - Tạo đối tượng `Trainer(...)` và gọi `trainer.train()`.
- [ ] **7. Đánh giá mô hình sau khi Fine-tune (Evaluate)**:
  - Gọi `trainer.evaluate()` trên tập test/validation và thử nghiệm dự đoán trên vài câu văn mới.

---

## 📚 Tài liệu tham khảo (Từ Slide bài giảng)
- [Hugging Face Docs — Fine-tune a pretrained model](https://huggingface.co/docs/transformers/en/training#fine-tune-a-pretrained-model)
- [Hugging Face Blog — Getting Started with Sentiment Analysis using Python](https://huggingface.co/blog/sentiment-analysis-python)
- [Kaggle — Sentiment Analysis using Hugging Face](https://www.kaggle.com/code/gauravduttakiit/sentiment-analysis-using-huggingface)
- [Kaggle — Fine-tuning BERT for Text Classification](https://www.kaggle.com/code/neerajmohan/fine-tuning-bert-for-text-classification)
