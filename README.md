# AI PDF Chatbot - Streamlit Edition

A production-ready RAG-powered PDF chat application that runs entirely in Streamlit Cloud.

## Features

- **Multi-PDF Upload** - Upload and process multiple PDF documents
- **AI Chat** - Ask questions and get citation-backed answers
- **Semantic Search** - OpenAI embeddings + numpy cosine similarity
- **Summarization** - Generate comprehensive document summaries
- **Document Comparison** - Compare multiple documents
- **Flashcards** - Auto-generate study flashcards
- **Quiz Generator** - Create MCQ quizzes from your documents
- **Dashboard** - Analytics and usage tracking
- **Premium UI** - White & Bubble Red theme with glassmorphism

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# 3. Run
streamlit run app.py
```

App opens at `http://localhost:8501`

## Deploy to Streamlit Cloud

1. Push this `streamlit/` folder to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Add `OPENAI_API_KEY` to **App Secrets** (Settings → Secrets)
5. Deploy!

## How It Works

1. **PDF Processing**: `pdfplumber` extracts text page-by-page
2. **Chunking**: Intelligent sentence-aware chunking with overlap
3. **Embeddings**: OpenAI `text-embedding-3-small` API (no local models)
4. **Search**: Pure numpy cosine similarity (no FAISS needed)
5. **RAG**: Top-k chunks fed to GPT-4o-mini with citation prompts
6. **Chat Memory**: Last 6 messages maintained for context

## Tech Stack

- **Frontend**: Streamlit
- **PDF Parsing**: pdfplumber, PyPDF2
- **Embeddings**: OpenAI API (text-embedding-3-small)
- **Search**: Numpy cosine similarity
- **LLM**: OpenAI GPT-4o-mini
- **Styling**: Custom CSS with glassmorphism

## Why This Works on Streamlit Cloud

- **No heavy dependencies**: Removed torch, transformers, sentence-transformers, faiss-cpu
- **No compilation needed**: All packages are pure Python wheels
- **Fast install**: ~5 dependencies vs 50+ in the full version
- **Reliable**: Uses OpenAI API for embeddings instead of local models
