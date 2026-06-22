import os
import streamlit as st
import numpy as np
from config import GEMINI_API_KEY, DEFAULT_THRESHOLD, DEFAULT_PDF_PATH, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from rag import RAGEngine, extract_text_from_pdf, split_text_into_chunks

# ==============================================================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==============================================================================
st.set_page_config(
    page_title="Universal RAG Document Chatbot",
    page_icon="📚",
    layout="centered"
)

# Custom Premium CSS Injection
st.markdown(
    """
    <style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Background and global elements */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #0f1e36 100%);
        color: #f1f5f9;
    }
    
    /* Header Gradient Text */
    .header-gradient {
        background: linear-gradient(90deg, #38bdf8 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.4rem;
        margin-bottom: 2px;
        text-align: center;
    }
    .subheader-text {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 25px;
        text-align: center;
        font-weight: 400;
    }
    
    /* Styled Chat Bubble Wrapper */
    div[data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.45) !important;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 18px !important;
        margin-bottom: 12px;
        box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(10px);
        transition: all 0.2s ease-in-out;
    }
    
    div[data-testid="stChatMessage"]:hover {
        border-color: rgba(255, 255, 255, 0.08);
        transform: translateY(-1px);
    }
    
    /* Distinguish Assistant from User bubble */
    div[data-testid="stChatMessage"][data-test-user="assistant"] {
        border-left: 4px solid #38bdf8 !important;
    }
    
    div[data-testid="stChatMessage"][data-test-user="user"] {
        border-right: 4px solid #6366f1 !important;
        background-color: rgba(99, 102, 241, 0.08) !important;
    }
    
    /* Badges */
    .source-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 10px;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    
    .badge-internal {
        background-color: rgba(14, 116, 144, 0.15) !important;
        color: #22d3ee !important;
        border: 1px solid rgba(14, 116, 144, 0.4) !important;
    }
    
    .badge-global {
        background-color: rgba(245, 158, 11, 0.15) !important;
        color: #fbbf24 !important;
        border: 1px solid rgba(245, 158, 11, 0.4) !important;
    }
    
    /* Glassmorphism Sidebar */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    
    /* Diagnostics card */
    .diagnostic-card {
        background-color: rgba(15, 23, 42, 0.6);
        border: 1px dashed rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 12px;
        margin-top: 8px;
        font-size: 0.85rem;
    }
    
    .diagnostic-title {
        color: #64748b;
        font-weight: 600;
        margin-bottom: 6px;
    }
    
    /* Quick Prompt Buttons styling */
    .stButton > button {
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background-color: rgba(30, 41, 59, 0.4) !important;
        color: #e2e8f0 !important;
        transition: all 0.2s ease;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
    }
    
    .stButton > button:hover {
        border-color: #38bdf8 !important;
        background-color: rgba(56, 189, 248, 0.08) !important;
        color: #38bdf8 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(56, 189, 248, 0.1);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# 2. STATE MANAGEMENT & RAG INITIALIZATION
# ==============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "temp_prompt" not in st.session_state:
    st.session_state.temp_prompt = None

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None

if "indexed_chunks" not in st.session_state:
    st.session_state.indexed_chunks = {}  # {filename: list_of_chunks}

if "api_key" not in st.session_state:
    st.session_state.api_key = GEMINI_API_KEY

if "rag_ready" not in st.session_state:
    st.session_state.rag_ready = False

# Helper function to reload / rebuild the index from cached chunks
def rebuild_rag_index():
    all_chunks = []
    for chunks_list in st.session_state.indexed_chunks.values():
        all_chunks.extend(chunks_list)
    
    if st.session_state.rag_engine and all_chunks:
        with st.spinner("Đang xây dựng chỉ mục Vector DB..."):
            st.session_state.rag_engine.build_index(all_chunks)
            st.session_state.rag_ready = True
    else:
        st.session_state.rag_ready = False

# Helper function to add a document's chunks and rebuild
def add_document_chunks(filename, chunks):
    st.session_state.indexed_chunks[filename] = chunks
    rebuild_rag_index()

# Initialize or reinitialize RAG Engine when API key changes
if st.session_state.rag_engine is None or st.session_state.rag_engine.client.api_key != st.session_state.api_key:
    st.session_state.rag_engine = RAGEngine(api_key=st.session_state.api_key)
    
    # Auto-load default PDF if it exists and hasn't been loaded
    if DEFAULT_PDF_PATH and DEFAULT_PDF_PATH not in st.session_state.indexed_chunks and os.path.exists(DEFAULT_PDF_PATH):
        try:
            text = extract_text_from_pdf(DEFAULT_PDF_PATH)
            chunks = split_text_into_chunks(text, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
            st.session_state.indexed_chunks[DEFAULT_PDF_PATH] = chunks
            rebuild_rag_index()
        except Exception as e:
            st.error(f"Lỗi nạp file mặc định: {e}")

# ==============================================================================
# 3. SIDEBAR CONFIGURATION & TOOL BOX
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛠️ RAG AI Control Panel")
    st.write("Hệ thống trợ lý đọc và phân tích tài liệu thông minh.")
    st.divider()
    
    # API Settings
    api_key_input = st.text_input(
        "API Key Google Gemini",
        value=st.session_state.api_key,
        type="password",
        help="Khởi tạo mặc định từ file .env. Bạn có thể thay đổi ở đây nếu cần."
    )
    if api_key_input != st.session_state.api_key:
        st.session_state.api_key = api_key_input
        st.session_state.rag_engine = RAGEngine(api_key=api_key_input)
        rebuild_rag_index()
        st.success("Đã cập nhật API Key mới!")
    
    # RAG Settings
    st.markdown("#### ⚙️ Cấu hình RAG")
    similarity_threshold = st.slider(
        "Ngưỡng Tương đồng FAISS (Threshold)",
        min_value=0.1,
        max_value=1.5,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help="Khoảng cách hình học L2 tối đa để chấp nhận nội dung là 'nội bộ'. Trị số càng nhỏ yêu cầu độ khớp thông tin càng cao."
    )
    
    # Dynamic Document Upload
    st.markdown("#### 📁 Tải lên Tài liệu (.PDF)")
    uploaded_file = st.file_uploader(
        "Hãy tải tệp tài liệu PDF của bạn lên đây để AI nghiên cứu và trả lời:",
        type=["pdf"]
    )
    if uploaded_file is not None:
        filename = uploaded_file.name
        if filename not in st.session_state.indexed_chunks:
            try:
                with st.spinner(f"Đang phân tích {filename}..."):
                    temp_dir = "./scratch"
                    os.makedirs(temp_dir, exist_ok=True)
                    temp_path = os.path.join(temp_dir, filename)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    text = extract_text_from_pdf(temp_path)
                    chunks = split_text_into_chunks(text, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
                    add_document_chunks(filename, chunks)
                    st.success(f"Đã lập chỉ mục: {filename} ({len(chunks)} chunks)")
            except Exception as e:
                st.error(f"Lỗi xử lý tệp: {str(e)}")
    
    # Index Status Info
    st.markdown("#### 📊 Trạng thái Kho dữ liệu")
    if len(st.session_state.indexed_chunks) > 0:
        st.markdown("🟢 **FAISS Index Sẵn sàng**")
        st.write(f"- Số tài liệu: `{len(st.session_state.indexed_chunks)}` file")
        total_chunks = sum(len(c) for c in st.session_state.indexed_chunks.values())
        st.write(f"- Tổng số chunks: `{total_chunks}` đoạn văn")
    else:
        st.markdown("🔴 **Kho dữ liệu trống**")
        st.caption("Hãy tải lên 1 file PDF để bắt đầu tìm kiếm thông tin theo tài liệu.")
        
    st.divider()
    
    # Diagnostic control
    show_diagnostics = st.toggle("Hiển thị phân tích kĩ thuật FAISS", value=True)
    
    # Reset actions
    if st.button("🔄 Làm mới Cuộc chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
        
    if st.button("🗑️ Xóa Kho tài liệu đã tải", use_container_width=True):
        st.session_state.indexed_chunks = {}
        rebuild_rag_index()
        st.success("Đã dọn dẹp sạch kho tài liệu.")
        st.rerun()

# ==============================================================================
# 4. CHAT HEADERS & LAYOUT
# ==============================================================================
st.markdown('<div class="header-gradient">Universal RAG AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subheader-text">Hỏi đáp thông minh và trích xuất thông tin trực tiếp từ tài liệu của bạn</div>', unsafe_allow_html=True)

# Quick Prompts Section
if st.session_state.get("rag_ready", False):
    st.write("💡 **Hành động nhanh trên tài liệu:**")
    cols = st.columns(4)
    prompts_list = [
        ("📝 Tóm tắt tài liệu", "Hãy tóm tắt ngắn gọn và súc tích nội dung chính của tài liệu này."),
        ("🔑 Ý chính quan trọng", "Liệt kê các luận điểm hoặc ý chính quan trọng nhất trong tài liệu này."),
        ("📋 Cấu trúc tài liệu", "Tài liệu này bao gồm những phần chính nào? Hãy mô tả cấu trúc của nó."),
        ("❓ Gợi ý câu hỏi", "Đề xuất 3 câu hỏi quan trọng mà tôi nên hỏi dựa trên nội dung tài liệu này.")
    ]

    for idx, (label, prompt_text) in enumerate(prompts_list):
        with cols[idx]:
            if st.button(label, use_container_width=True, key=f"quick_prompt_{idx}"):
                st.session_state.temp_prompt = prompt_text
else:
    st.info("💡 **Gợi ý**: Hãy tải một tài liệu PDF ở sidebar bên trái lên để mở khóa các tính năng phân tích nhanh tài liệu.")

# ==============================================================================
# 5. CONVERSATION VIEW
# ==============================================================================
# Draw chat logs
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "source" in msg:
            badge_class = "badge-internal" if msg["source"] == "internal" else "badge-global"
            badge_text = "⚡ Trích xuất từ Tài liệu đã tải" if msg["source"] == "internal" else "🌐 Kiến thức Toàn cầu"
            st.markdown(f'<span class="source-badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)
            
        st.markdown(msg["content"])
        
        # Show diagnostics if available and enabled
        if msg["role"] == "assistant" and "diagnostics" in msg and show_diagnostics and msg["source"] == "internal":
            diag = msg["diagnostics"]
            st.markdown(
                f"""
                <div class="diagnostic-card">
                    <div class="diagnostic-title">🔍 Chi tiết chẩn đoán FAISS:</div>
                    <div>• <b>Khoảng cách khớp nhất:</b> <code>{diag['distance']:.4f}</code> (Ngưỡng đặt: <code>{diag['threshold']:.2f}</code>)</div>
                    <div>• <b>Khớp nội bộ:</b> <code>ĐẠT</code></div>
                    <div>• <b>Trích đoạn khớp nhất:</b> <i>"{diag['snippet']}"</i></div>
                </div>
                """,
                unsafe_allow_html=True
            )

# ==============================================================================
# 6. USER INPUT & QUERY PROCESSING
# ==============================================================================
cau_hoi_user = st.chat_input("Nhập câu hỏi của bạn tại đây...")

# Check if quick prompt was clicked
if st.session_state.temp_prompt:
    cau_hoi_user = st.session_state.temp_prompt
    st.session_state.temp_prompt = None

if cau_hoi_user:
    # 1. Print User message
    with st.chat_message("user"):
        st.markdown(cau_hoi_user)
    st.session_state.messages.append({"role": "user", "content": cau_hoi_user})
    
    # 2. Assistant thinking process
    with st.chat_message("assistant"):
        with st.spinner("Hệ thống AI đang phân tích tài liệu..."):
            try:
                # Initialize variables
                source = "global"
                matched_snippet = "Không tìm thấy đoạn văn phù hợp trong tài liệu."
                khoang_cach = 999.0
                matched_text = ""
                
                # Check RAG DB
                if st.session_state.get("rag_ready", False) and st.session_state.rag_engine:
                    search_results = st.session_state.rag_engine.search_similar(cau_hoi_user, k=2)
                    if search_results:
                        best_match = search_results[0]
                        khoang_cach = best_match["distance"]
                        matched_snippet = best_match["content"][:150] + "..."
                        
                        # Check threshold
                        if khoang_cach < similarity_threshold:
                            source = "internal"
                            matched_text = "\n\n---\n\n".join([res["content"] for res in search_results])
                
                # Build Conversation History for LLM Memory
                chuoi_lich_su = ""
                recent_messages = st.session_state.messages[:-1][-8:]
                for msg in recent_messages:
                    vai_tro = "Người dùng" if msg["role"] == "user" else "Trợ lý AI"
                    chuoi_lich_su += f"- {vai_tro}: {msg['content']}\n"
                
                # Choose LLM Prompt Template based on matching result
                if source == "internal":
                    prompt_template = f"""
Bạn là một trợ lý AI phân tích tài liệu chuyên nghiệp.
Nhiệm vụ của bạn là giải thích, tóm tắt hoặc trả lời câu hỏi của người dùng dựa trên [TÀI LIỆU CĂN CỨ] được tải lên dưới đây.

Hãy trả lời một cách lịch sự, chuyên nghiệp, rõ ràng và có cấu trúc mạch lạc (sử dụng list, in đậm, hoặc bảng nếu phù hợp).
Tuyệt đối chỉ sử dụng thông tin trong [TÀI LIỆU CĂN CỨ] để trả lời. Không tự ý bịa đặt hoặc suy diễn các thông tin nằm ngoài nội dung tài liệu.
Nếu câu hỏi của người dùng không được đề cập hay giải quyết trong tài liệu căn cứ, hãy lịch sự thông báo là thông tin này không tìm thấy trong tài liệu tải lên.

[TÀI LIỆU CĂN CỨ]:
{matched_text}

[LỊCH SỬ CUỘC HỘI THOẠI]:
{chuoi_lich_su if chuoi_lich_su else "Chưa có hội thoại trước đó."}

[CÂU HỎI MỚI NHẤT CỦA USER]:
{cau_hoi_user}

Soạn thảo câu trả lời bằng tiếng Việt:
"""
                    badge_class = "badge-internal"
                    badge_text = "⚡ Trích xuất từ Tài liệu đã tải"
                else:
                    prompt_template = f"""
Bạn là một trợ lý AI thông minh toàn năng.
Câu hỏi của người dùng nằm ngoài nội dung tài liệu đã tải lên (hoặc không có tài liệu nào được tải lên).
Hãy sử dụng kho kiến thức xã hội/công nghệ toàn cầu rộng lớn của bạn để giải đáp thắc mắc của họ một cách chi tiết và hữu ích nhất.
Tuy nhiên, hãy mở đầu câu trả lời bằng một lưu ý nhẹ nhàng rằng câu hỏi này nằm ngoài tài liệu đã tải lên (hoặc hiện tại chưa có tài liệu nào được tải lên), sau đó mới cung cấp giải đáp chi tiết cho họ.

[LỊCH SỬ CUỘC HỘI THOẠI]:
{chuoi_lich_su if chuoi_lich_su else "Chưa có hội thoại trước đó."}

[CÂU HỎI MỚI NHẤT CỦA NGƯỜI DÙNG]:
{cau_hoi_user}

Trả lời chi tiết, mượt mà và lịch sự bằng tiếng Việt:
"""
                    badge_class = "badge-global"
                    badge_text = "🌐 Kiến thức Toàn cầu"
                
                # Call LLM
                cau_tra_loi = st.session_state.rag_engine.client.generate_content(prompt_template, temperature=0.3)
                
                # Print Badge and Content
                st.markdown(f'<span class="source-badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)
                st.markdown(cau_tra_loi)
                
                # Diagnostic logs UI
                diagnostics_data = {
                    "distance": khoang_cach,
                    "threshold": similarity_threshold,
                    "snippet": matched_snippet
                }
                
                if show_diagnostics and source == "internal":
                    st.markdown(
                        f"""
                        <div class="diagnostic-card">
                            <div class="diagnostic-title">🔍 Chi tiết chẩn đoán FAISS:</div>
                            <div>• <b>Khoảng cách khớp nhất:</b> <code>{khoang_cach:.4f}</code> (Ngưỡng đặt: <code>{similarity_threshold:.2f}</code>)</div>
                            <div>• <b>Khớp nội bộ:</b> <code>ĐẠT</code></div>
                            <div>• <b>Trích đoạn khớp nhất:</b> <i>"{matched_snippet}"</i></div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                # Append assistant reply to state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": cau_tra_loi,
                    "source": source,
                    "diagnostics": diagnostics_data
                })
                
            except Exception as e:
                st.error(f"Hệ thống gặp sự cố trong quá trình xử lý: {str(e)}")
                st.info("Hãy kiểm tra lại kết nối mạng hoặc tính hợp lệ của API Key trong sidebar.")