# 📚 Universal RAG Document AI Assistant

Hệ thống RAG Chatbot thông minh hỗ trợ đọc, phân tích và trả lời câu hỏi dựa trên tài liệu cá nhân tải lên. Dự án được xây dựng trên kiến trúc phân lớp chuyên nghiệp (Modular Architecture) kết hợp cơ sở dữ liệu vector cục bộ (FAISS) và mô hình ngôn ngữ lớn Google Gemini.

---

## 🌟 Tính năng Nổi bật

*   **RAG (Retrieval-Augmented Generation)**: Tự động trích xuất thông tin chính xác từ các tài liệu PDF do người dùng tải lên để trả lời câu hỏi.
*   **Rẽ nhánh xử lý thông minh (Hybrid AI)**: Tự động tính toán khoảng cách hình học L2 bằng FAISS để phân biệt giữa câu hỏi thuộc tài liệu (trả lời dựa trên ngữ cảnh) và câu hỏi ngoài lề (sử dụng kiến thức xã hội mở).
*   **Hỗ trợ đa tài liệu động (Multi-document Indexing)**: Người dùng có thể kéo thả và tải trực tiếp các tệp PDF bổ sung từ giao diện web, hệ thống sẽ tự động ghép dữ liệu và lập chỉ mục lại ngay lập tức.
*   **Giao diện Web cao cấp (Premium UI/UX)**:
    *   Thiết kế theo xu hướng Dark Mode hiện đại (Slate/Indigo).
    *   Sử dụng phông chữ *Plus Jakarta Sans*, hiệu ứng bo tròn góc mềm mại và đổ bóng sâu.
    *   Hộp chẩn đoán kỹ thuật (FAISS Diagnostics) trực quan hiển thị khoảng cách khớp vector của các kết quả.
    *   Hệ thống các nút bấm hành động nhanh (Quick Prompts) các chủ đề thường gặp như tóm tắt, liệt kê ý chính, phân tích cấu trúc và gợi ý câu hỏi.

---

## 🛠️ Stack Công nghệ Sử dụng

*   **Frontend & Web UI**: Streamlit, Custom HTML/CSS
*   **Vector Database**: FAISS (Facebook AI Similarity Search)
*   **Embedding & LLM**: Google Gemini API (`gemini-embedding-2`, `gemini-flash-latest`)
*   **Libraries**: NumPy, PyPDF, Python-Dotenv, Requests

---

## 📁 Cấu trúc Dự án

```text
├── .env.example          # Tệp tin ví dụ cấu hình biến môi trường
├── .gitignore            # Ngăn đẩy file bảo mật (.env, cache) lên Github
├── requirements.txt      # Định nghĩa các thư viện phụ thuộc
├── config.py             # Quản lý cấu hình hệ thống và hằng số
├── gemini_client.py      # Client giao tiếp API Gemini
├── rag.py                # Xử lý PDF text extraction, chunking & FAISS
└── app.py                # Giao diện chính và luồng xử lý ứng dụng
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy ứng dụng

### 1. Tải dự án và cài đặt thư viện
Mở Terminal tại thư mục dự án và chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

### 2. Cấu hình khóa API (Gemini API Key)
*   Sao chép tệp tin cấu hình mẫu `.env.example` thành tệp tin `.env`:
    ```bash
    copy .env.example .env
    ```
*   Mở file `.env` và điền mã API Key của bạn vào:
    ```env
    GEMINI_API_KEY=điền_mã_api_key_của_bạn_vào_đây
    ```

### 3. Khởi chạy máy chủ phát triển
Khởi chạy ứng dụng Web UI bằng Streamlit:
```bash
streamlit run app.py
```
Ứng dụng sẽ tự động mở ra trên trình duyệt của bạn (mặc định tại địa chỉ `http://localhost:8501`).

---

## ⚙️ Cơ chế Phân tích RAG (Threshold)

*   **Dưới ngưỡng (Khoảng cách < Ngưỡng)**: Hệ thống nhận diện câu hỏi liên quan tới thông tin trong tài liệu đã tải lên. AI sẽ được cung cấp ngữ cảnh chính xác từ các đoạn trích xuất tài liệu (chunks) để trả lời trung thực.
*   **Vượt ngưỡng (Khoảng cách >= Ngưỡng)**: Hệ thống nhận diện câu hỏi ngoài phạm vi tài liệu. AI sẽ linh hoạt chuyển sang chế độ Kiến thức mở toàn cầu để giải đáp cho người dùng một cách tự nhiên.
