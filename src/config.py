import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()

# OpenAI-compatible settings
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()

# EPAM DIAL (Azure OpenAI compatible) settings
DIAL_ENDPOINT = os.getenv("DIAL_ENDPOINT", "").strip()
DIAL_API_KEY = os.getenv("DIAL_API_KEY", "").strip()
DIAL_API_VERSION = os.getenv("DIAL_API_VERSION", "2024-02-01").strip()
DIAL_DEPLOYMENT = os.getenv("DIAL_DEPLOYMENT", "").strip()

# Qdrant settings
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
COLLECTION = os.getenv("QDRANT_COLLECTION", "university_documents").strip()

# Embedding & Retrieval settings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "750"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "5"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.25"))
