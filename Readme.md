# 🦉 Scholr: Advanced RAG Knowledge Assistant

Scholr is a premium, high-performance Retrieval-Augmented Generation (RAG) platform designed to transform your documents into an interactive knowledge base. Built with a focus on speed, accuracy, and a stunning user experience, Scholr leverages cutting-edge LLMs and vector databases to help you analyze any content depth.

## ✨ Key Features

- **🚀 Lightning Fast Inference**: Powered by **Groq** for near-instant responses using Llama 3 models.
- **📄 Multi-Format Processing**: Intelligent parsing of **PDF, DOCX, PPTX, MD, and TXT** files using **LlamaParse** + native handlers.
- **🔒 Strict Context Mode**: Enhanced system prompting ensures the assistant refuses to hallucinate—answers are grounded strictly in retrieved document content, with clear fallbacks when context is insufficient.
- **🧠 Paragraph-Aware Intelligence**: Advanced chunking strategies that maintain context by respecting document structure and paragraph breaks.
- **🔍 Transparent Retrieval**: View exact source citations, document snippets, and relevance scores for every answer.
- **🎨 Elite UI/UX**: A modern, glassmorphic dark-mode interface built with Streamlit for a premium SaaS feel.

## 🛠️ Technical Stack

- **Frontend**: Streamlit (with custom Glassmorphic CSS)
- **Orchestration**: LlamaIndex & LangChain
- **LLM**: Groq (Llama-3.1-8B / Llama-3.3-70B)
- **Vector Database**: Qdrant
- **Embeddings**: FastEmbed (BAAI/bge-base-en-v1.5)
- **Parsing**: LlamaParse (primary), PyPDF2, python-docx, python-pptx, native Markdown & plain-text handlers

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [Groq API Key](https://console.groq.com)
- [Qdrant Cloud/Local Instance](https://qdrant.tech/)
- [LlamaParse API Key](https://cloud.llamaindex.ai/)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Usman-B-Faisal/Scholr-Document-Intelligence.git
   cd Scholr
   ```

2. **Set up virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_key
   QDRANT_URL=your_qdrant_url
   QDRANT_API_KEY=your_qdrant_key
   PARSE_API_KEY=your_llamaparse_key
   ```

### 🏃 Running Scholr

Start the application with Streamlit:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

## 📁 Project Structure

- `app.py`: Main Streamlit application and UI logic.
- `rag_pipeline.py`: Core RAG engine, indexing, and retrieval logic.
- `util.py`: UI helper functions and styling components.
- `storage/`: Local persistence for indices and logs.

---
