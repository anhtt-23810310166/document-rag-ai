import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# API Configuration
# Fallback to the user's provided API key if not found in environmental variables
DEFAULT_API_KEY = ""
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", DEFAULT_API_KEY)

# Model Configurations
GEMINI_MODEL = "gemini-flash-latest"
EMBEDDING_MODEL = "gemini-embedding-2"

# RAG Configurations
DEFAULT_THRESHOLD = 0.8  # Default geometry distance threshold
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

# File Paths
DEFAULT_PDF_PATH = None
