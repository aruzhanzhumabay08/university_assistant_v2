# 🎓 University Knowledge Base RAG Assistant

A Retrieval-Augmented Generation (RAG) AI assistant that answers student questions about academic policies, courses, exams, scholarships, dormitories, and campus services using **Qdrant**, **Sentence-Transformers**, **EPAM DIAL / OpenAI-compatible LLMs**, and **Streamlit**.

## 🎬 Demo Video
- **Video Walkthrough Link**: `[PASTE_YOUR_PUBLIC_VIDEO_LINK_HERE]`

## 📋 Project Overview
- **Main Idea**: Give students an instant, citation-backed Q&A assistant over university handbooks and regulations, eliminating manual document searching while preventing LLM hallucinations.
- **Full Technical & Design Documentation**: See [`docs/architecture.md`](docs/architecture.md) for architecture diagrams, dataset design, technical requirements, and limitations.

## 🏗️ Architecture Flow
1. **Source Dataset** (`data/documents/`): 6 structured university policy documents (`.md`, `.txt`, `.pdf` supported).
2. **Ingestion & Chunking** (`src/ingestion.py`): Section-aware splitting with metadata extraction (`title`, `category`, `section`).
3. **Embeddings** (`src/embeddings.py`): `sentence-transformers/all-MiniLM-L6-v2` (384-dim normalized vectors).
4. **Vector Database** (`src/vector_database.py` + `docker-compose.yml`): Local Qdrant instance with cosine similarity, category filtering, and score thresholding.
5. **LLM Client** (`src/llm_client.py`): Supports EPAM DIAL (`LLM_PROVIDER=dial`) and OpenAI-compatible APIs (`LLM_PROVIDER=openai`).
6. **RAG Pipeline & UI** (`src/rag_pipeline.py`, `src/app.py`): Interactive Streamlit chat app with live Qdrant status, category filter, Top-K slider, and expandable source citations.

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- Docker Desktop (running)
- LLM API Key (EPAM DIAL, OpenAI, Google Gemini OpenAI-compatible endpoint, or Groq)

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` and fill in your LLM credentials (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` or `DIAL_*` variables).

### 4. Start Qdrant Vector Database
```bash
docker compose up -d
```
Verify Qdrant dashboard at: `http://localhost:6333/dashboard`

### 5. Ingest University Documents
```bash
python -m scripts.ingest_documents --reset
```

### 6. Verify All Components (Optional)
```bash
python -m scripts.verify_system
```

### 7. Launch the Streamlit Web App
```bash
streamlit run src/app.py
```

## 🧪 Sample Questions to Test
- *"What is the minimum GPA required to keep a Third-Class Merit Scholarship?"*
- *"How many days do I have to submit a formal grade appeal?"*
- *"Can I use an electric hotpot or rice cooker in my dormitory room?"*
- *"What are the library opening hours during final exams?"*
- *"What is the university policy on parking drones on campus?"* *(Tests hallucination resistance — should state the documents do not cover this.)*
