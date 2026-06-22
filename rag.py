import os
import numpy as np
import faiss
from pypdf import PdfReader
from gemini_client import GeminiClient

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts all text from a PDF file.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
        
    try:
        reader = PdfReader(pdf_path)
        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts)
    except Exception as e:
        raise Exception(f"Failed to read PDF file: {str(e)}")

def split_text_into_chunks(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list:
    """
    Splits text into chunks of clean paragraphs or sentences, aiming for chunk_size with overlap.
    """
    if not text:
        return []
        
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = []
    current_length = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # If paragraph is unusually long, split it by sentences
        if len(para) > chunk_size:
            sentences = para.replace(".\n", ". ").split(". ")
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                sentence += "."
                
                if current_length + len(sentence) > chunk_size:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                    # Simple overlap: carry over the last sentence if possible
                    if len(current_chunk) > 0:
                        overlap_item = current_chunk[-1]
                        current_chunk = [overlap_item, sentence]
                        current_length = len(overlap_item) + len(sentence) + 1
                    else:
                        current_chunk = [sentence]
                        current_length = len(sentence)
                else:
                    current_chunk.append(sentence)
                    current_length += len(sentence) + 1
        else:
            if current_length + len(para) > chunk_size:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                # Simple overlap: carry over last paragraph
                if len(current_chunk) > 0:
                    overlap_item = current_chunk[-1]
                    current_chunk = [overlap_item, para]
                    current_length = len(overlap_item) + len(para) + 2
                else:
                    current_chunk = [para]
                    current_length = len(para)
            else:
                current_chunk.append(para)
                current_length += len(para) + 2
                
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
        
    # Filter out empty or extremely small chunks (e.g. less than 10 characters)
    return [c.strip() for c in chunks if len(c.strip()) > 10]

class RAGEngine:
    def __init__(self, api_key=None):
        self.client = GeminiClient(api_key=api_key)
        self.chunks = []
        self.index = None
        self.dimension = None

    def build_index(self, chunks: list):
        """
        Embeds a list of text chunks and builds a FAISS index.
        Determines embedding dimensions dynamically from the API output.
        """
        if not chunks:
            self.chunks = []
            self.index = None
            return
            
        self.chunks = chunks
        
        # Get the first embedding to dynamically discover the dimension size
        first_embed = self.client.get_embedding(chunks[0])
        self.dimension = len(first_embed)
        
        # Initialize embeddings list and add the first one
        danh_sach_embeddings = [first_embed]
        
        # Get embedding for the rest of the chunks
        for chunk in chunks[1:]:
            danh_sach_embeddings.append(self.client.get_embedding(chunk))
            
        # Convert to numpy float32 matrix
        matrix_embeddings = np.array(danh_sach_embeddings).astype('float32')
        
        # Build FAISS Index L2
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(matrix_embeddings)

    def search_similar(self, query: str, k: int = 3) -> list:
        """
        Searches the FAISS index for the top k similar text chunks.
        Returns a list of dictionaries with matching chunk index, distance, and content.
        """
        if not self.index or not self.chunks:
            return []
            
        # Embed the query
        query_vector = np.array([self.client.get_embedding(query)]).astype('float32')
        
        # Search in FAISS
        k_val = min(k, len(self.chunks))
        distances, indices = self.index.search(query_vector, k=k_val)
        
        results = []
        for i in range(k_val):
            idx = indices[0][i]
            dist = distances[0][i]
            if idx != -1:  # -1 means not found in FAISS
                results.append({
                    "index": int(idx),
                    "distance": float(dist),
                    "content": self.chunks[idx]
                })
        return results

    def load_pdf_and_index(self, pdf_path: str, chunk_size: int = 800, chunk_overlap: int = 150):
        """
        High-level function to extract PDF text, chunk it, and rebuild the FAISS index.
        """
        text = extract_text_from_pdf(pdf_path)
        chunks = split_text_into_chunks(text, chunk_size, chunk_overlap)
        self.build_index(chunks)
        return len(chunks)
