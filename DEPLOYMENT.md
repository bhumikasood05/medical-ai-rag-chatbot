# Deployment Guide — MedRAG AI

MedRAG AI ships with **two runnable entrypoints**:
- **Custom Web App (Recommended):** `server.py` (`Starlette + Uvicorn`) serving `web/`
- **Legacy Streamlit UI:** `app.py` (`Streamlit`)

Both work in **Extractive Demo Mode** with **no API key required**. Set `GROQ_API_KEY` as a runtime secret to enable live Groq Llama 3.1 generation.

---

## 1. Local Development

```powershell
git clone https://github.com/bhumikasood05/medical-ai-rag-chatbot.git
cd medical-ai-rag-chatbot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # Optional: add GROQ_API_KEY
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8501
```

Or run the Streamlit interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 2. Render Deployment (Blueprint via `render.yaml`)

1. Push the repository to GitHub (`main` branch).
2. Sign in to [Render](https://render.com/) and click **New → Blueprint**.
3. Select `bhumikasood05/medical-ai-rag-chatbot`.
4. Render reads `render.yaml` automatically (`healthCheckPath: /api/status`).
5. *(Optional)* Add `GROQ_API_KEY` in the **Environment** tab (never commit `.env`).
6. Deploy and verify `https://<your-service>.onrender.com/api/status`.

---

## 3. Docker Deployment

```bash
docker build -t medrag-ai .
docker run -p 8501:8501 medrag-ai
```

To enable live Groq LLM generation without baking secrets into the image:

```bash
docker run -p 8501:8501 -e GROQ_API_KEY=your_key_here medrag-ai
```

---

## 4. Streamlit Community Cloud (Optional)

1. Visit [share.streamlit.io](https://share.streamlit.io/) and choose `bhumikasood05/medical-ai-rag-chatbot`.
2. Set **Main file path** to `app.py`.
3. *(Optional)* Add `GROQ_API_KEY` under **Advanced settings → Secrets**.
4. Deploy.

---

## 5. Hugging Face Spaces Compatibility

- **Supported via Docker Space:** Select **SDK: Docker** on Hugging Face Spaces. The included `Dockerfile` exposes port `8501` — set `app_port: 8501` in the Space `README.md` YAML frontmatter.
- **Supported via Streamlit Space:** Alternatively, copy the repo and point to `app.py`.
- **Resource Note:** Free CPU tiers work smoothly with the lightweight runtime (no multi-GB `torch` weights required). Add `sentence-transformers` + `faiss-cpu` only when adequate RAM (≥ 2 GB) is available.
