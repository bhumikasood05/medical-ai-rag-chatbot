# Medical AI RAG Chatbot (Learning Prototype)

An early learning project exploring **Retrieval-Augmented Generation (RAG)** over user-uploaded medical PDF documents using **Streamlit**, **LangChain**, **FAISS**, **HuggingFace embeddings**, and **Groq (`llama-3.1-8b-instant`)**.

> **Educational Disclaimer:** For educational and learning purposes only. This is **not** a medical diagnostic tool and does not replace professional healthcare advice.
>
> **Evolution Note:** This repository is my earlier RAG learning experiment. For more complete, modular implementations, see [AI-StudyMate](https://github.com/bhumikasood05/AI-StudyMate) and [SahayakAI](https://github.com/bhumikasood05/SahayakAI).

---

## Key Features

- Upload a medical PDF and extract its text with `pypdf`
- Split text into overlapping chunks and index with FAISS + `sentence-transformers/all-MiniLM-L6-v2`
- Ask questions in a Streamlit chat interface with strict *"answer only from provided context"* prompting
- Source filename display and conversation history reset
- Sample educational `.txt` reference files under `data/`

## Tech Stack (Verified from Code)

- **UI:** Streamlit
- **RAG & Orchestration:** LangChain (`langchain-groq`, `langchain-huggingface`, `langchain-community`, `langchain-text-splitters`)
- **Vector Search:** FAISS (`faiss-cpu`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM:** Groq API (`llama-3.1-8b-instant`)
- **PDF Parsing:** `pypdf`

## Project Structure

```text
medical-ai-rag-chatbot/
├── app_ui_new.py          # Streamlit chat interface
├── rag_langchain_new.py   # PDF loading, chunking, FAISS store, and RAG Q&A
├── llm.py                 # Standalone Groq LLM helper
├── embed_store.py         # Embedding / vector store experiment
├── llamaindex_app.py      # Separate LlamaIndex exploration script
├── llamaindex_test.py     # LlamaIndex test script
├── test_app.py            # Earlier Streamlit/app experiment
├── test_rag.py            # CLI smoke-test script (takes a PDF path)
├── data/                  # Sample educational medical topic .txt files
├── .env.example           # Safe environment variable placeholder
├── requirements.txt
└── README.md
```

## Setup & Run Locally

```bash
git clone https://github.com/bhumikasood05/medical-ai-rag-chatbot.git
cd medical-ai-rag-chatbot
python -m venv .venv
```

Activate the environment and install dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Add your real GROQ_API_KEY in .env
.\.venv\Scripts\python.exe -m streamlit run app_ui_new.py
```

CLI test (pass any local text-based PDF):

```powershell
.\.venv\Scripts\python.exe test_rag.py path\to\sample.pdf
```

## Security & Limitations

- Never commit `.env` or real API keys. If you previously forked or cloned an older commit, rotate any old keys immediately.
- `rag_langchain_new.py` stores the FAISS index and chat history in module globals — suitable for single-user local demos only, not multi-user production traffic.
- `app_ui_new.py` rebuilds the vector store on Streamlit reruns while a file remains uploaded; caching via `st.session_state` or `@st.cache_resource` is a good future enhancement.
- `llamaindex_*.py` scripts are separate experiments and require `llama-index` packages if run.

## License

MIT License — see [LICENSE](LICENSE).
