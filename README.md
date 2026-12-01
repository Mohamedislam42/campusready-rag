# CampusReady — RAG Academic Study Assistant

**Live Demo:** https://campusready-rag.streamlit.app/  
**GitHub:** https://github.com/Mohamedislam42/campusready-rag

## 1. Problem and idea
CampusReady helps university students turn general study-skills guidance into practical, structured study routines. It answers questions about weekly planning, active recall, spaced repetition, overlapping deadlines, lecture note-taking, exam preparation, focus, group study, academic reading, and burnout prevention. Its target users are university and college students.

The included knowledge base consists of **22 project-created Markdown documents** containing CampusReady's structured study protocols (such as the *Three-Layer Weekly Block Protocol*, *Four-Step Recall Loop*, *1-3-7-14 Review Cadence*, and *Three-Phase Exam Countdown*). They are original educational materials created for this project rather than official university policy or medical advice.

## 2. Features
- Local Markdown knowledge base (`22` distinct documents, indexed into `50` overlapping chunks).
- Paragraph-aware chunking (`120`-word chunk limit, `25`-word overlap) with source and chunk ID preservation.
- Sentence Transformers embeddings (`all-MiniLM-L6-v2`) with SHA-256 cache invalidation under `.cache/`.
- Explicit NumPy cosine similarity (`np.linalg.norm`, dot product, zero-vector guard).
- Top-K retrieval with similarity scores, chunk IDs, and source filenames.
- Pretrained LLM chat-completion integration supporting Groq, Gemini, OpenAI, and Hugging Face Inference APIs (evaluated with `qwen/qwen3.8-27b`).
- Streamlit chat interface with a RAG toggle, side-by-side RAG vs. No-RAG comparison mode, Top-K slider, and expandable retrieved sources.
- Paired RAG / non-RAG evaluation script (`12` test questions with retrieval `Hit@K` tracking) and unit tests.

## 3. Technologies and model choices
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, a compact 384-dimensional sentence embedding model suitable for semantic retrieval on local hardware.
- **LLM:** Pretrained LLM chat-completion API in `src/llm.py` (auto-detects `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `HF_TOKEN`; evaluated with `qwen/qwen3.8-27b` via Groq).
- **Retrieval:** Pure NumPy vector/matrix operations (`cosine_similarity` and `np.argsort`); no external vector database is used.

## 4. Project structure
```text
campusready_rag/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── data/documents/          # 22 project-created Markdown documents
├── src/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── llm.py
│   └── chatbot.py
├── evaluation/
│   ├── questions.json
│   ├── evaluate.py
│   └── results/
│       ├── evaluation_results.json
│       ├── evaluation_results.csv
│       └── evaluation_summary.md
└── tests/test_rag.py
```

## 5. RAG pipeline
1. `document_loader.py` loads non-empty `.md` and `.txt` files from `data/documents/` and preserves each filename.
2. `chunking.py` splits each document along paragraph boundaries into overlapping chunks (`chunk_size=120` words, `overlap=25` words by default), splitting any oversized paragraph with a sliding word window.
3. `embeddings.py` encodes all chunks with `all-MiniLM-L6-v2` and caches the float32 matrix in `.cache/document_embeddings.npy` alongside a SHA-256 fingerprint in `.cache/document_embeddings.meta.json`.
4. `retrieval.py` computes cosine similarity explicitly in NumPy, handles zero-norm vectors safely, ranks chunks in descending order, and returns the Top-K chunks with text, source, chunk ID, and similarity score.
5. `llm.py` injects the Top-K retrieved chunks into a grounded system/user prompt when RAG is enabled, or sends the question alone when RAG is disabled.
6. `app.py` provides the interactive Streamlit UI supporting RAG-only, baseline-only, and side-by-side comparison modes.

A similarity score is a ranking signal, not a calibrated probability of correctness.

## 6. Windows installation and launch

### Step 1 — Create and activate a virtual environment (recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2 — Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
The first run downloads `sentence-transformers/all-MiniLM-L6-v2` and caches it locally.

### Step 3 — Configure an LLM API key
1. Copy `.env.example` to `.env`.
2. Add a key for one supported provider (e.g., `GROQ_API_KEY` with `GROQ_MODEL=qwen/qwen3.8-27b`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `HF_TOKEN`).
Do not commit `.env` or share your API key.

### Step 4 — Run unit tests
```powershell
python -m pytest tests/ -v
```

### Step 5 — Run the paired evaluation (12 questions)
```powershell
python evaluation/evaluate.py
```
Outputs are saved to `evaluation/results/evaluation_results.json`, `evaluation/results/evaluation_results.csv`, and `evaluation/results/evaluation_summary.md`.

### Step 6 — Launch the Streamlit chatbot
```powershell
streamlit run app.py
```
Visit **http://localhost:8501** in your browser.

## 7. Evaluation results
- **Unit tests (`tests/test_rag.py`):** `7/7` passing (covers overlap chunking, multi-paragraph splitting, `>= 20` document corpus chunking, embedding cache invalidation, NumPy cosine similarity, dimension-mismatch validation, and Top-K ordering).
- **Paired RAG vs. Non-RAG evaluation (`evaluation/questions.json`, 12 questions, Top-K=4, `qwen/qwen3.8-27b` via Groq):**
  - **Corpus indexed:** `22` documents → `50` chunks.
  - **Retrieval accuracy:** `12/12` (`100.0%`) **Hit@4** and `12/12` (`100.0%`) **Top-1** exact expected-source match.
  - **Mean Top-1 Cosine Similarity:** `0.6637` (range `0.5117` to `0.7876`).
  - **Relevance & Correctness:** All 12 RAG answers directly answered the prompt and stayed grounded in CampusReady's retrieved protocols (e.g., *Three-Layer Weekly Block Protocol*, *Four-Step Recall Loop*, *Dependency-First Triage Matrix*, *Before-During-After Note Workflow*, *20-60-20 Study Session Split*, *Five-Milestone Assignment Pipeline*, *Three-Phase Exam Countdown*, *Four-Layer Confusion Diagnosis*, *Group Study Charter*, and *Sustainability Guardrail Routine*).
  - **RAG vs. Non-RAG comparison:** `11/12` clear RAG wins and `1/12` partial win (`Q3`, where `03_spaced_repetition.md::chunk-1` containing the exact `1-3-7-14` day cadence fell outside Top-4). All `12/12` RAG answers finished cleanly within the `450`-token output limit (`0/12` truncated), whereas `10/12` baseline non-RAG answers produced verbose generic lists that truncated mid-sentence or mid-table at the token limit.
  - Full paired outputs and per-question assessments are in [evaluation_summary.md](evaluation/results/evaluation_summary.md), [evaluation_results.csv](evaluation/results/evaluation_results.csv), and [evaluation_results.json](evaluation/results/evaluation_results.json).

## 8. Troubleshooting
- **API key missing:** ensure `.env` exists beside `app.py` with a valid key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `HF_TOKEN`) and restart Streamlit.
- **401/403:** verify the key, its permissions, and access to the selected model.
- **402:** account credits exhausted for the selected provider; switch providers or add credits.
- **429:** provider rate limit or quota reached; `src/llm.py` retries automatically using `Retry-After` backoff, or wait briefly.
- **Port already in use:** run `streamlit run app.py --server.port 8502`.
