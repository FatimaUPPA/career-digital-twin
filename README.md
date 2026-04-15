# Career Digital Twin 🤖

> Build and deploy your own AI agent to represent you to potential employers.

A fully portable, self-hosted AI agent that answers recruiters' questions about your professional profile — grounded exclusively in your own documents.

---

## How it works

```
Recruiter question
      │
      ▼
 Classify intent  ──► out_of_scope? ──► polite decline
      │
      ▼
 Retrieve chunks  (ChromaDB similarity search)
      │
      ▼
 Synthesise answer  (LLM, grounded in retrieved context)
      │
      ▼
 Guardrails check  (hallucination detection)
      │
      ▼
    Answer
```

The agent uses **LangGraph** for the pipeline, **ChromaDB** for vector storage, and any OpenAI-compatible LLM (Groq, OpenAI, Ollama). If it cannot find relevant information in your documents, it says so honestly rather than hallucinating.

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/your-username/career-digital-twin.git
cd career-digital-twin
pip install -r requirements.txt
```

### 2. Set your API keys

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY or OPENAI_API_KEY
```

### 3. Add your documents

Edit the markdown files in `docs/`:

| File | What to put there |
|---|---|
| `docs/cv.md` | Your CV / résumé |
| `docs/bio.md` | First-person professional bio |
| `docs/projects.md` | Project write-ups with tech stack |
| `docs/faq.md` | Answers to common recruiter questions |

You can add as many `.md` files as you like.

### 4. Configure the stack

Edit `config.yaml` to choose your LLM and embedding model:

```yaml
llm:
  provider: groq           # groq | openai | ollama
  model: llama-3.3-70b-versatile

embedding:
  provider: ollama         # ollama | openai
  model: nomic-embed-text
```

### 5. Ingest your documents

```bash
python ingest.py
```

This chunks your documents, embeds them, and stores them in ChromaDB.

### 6. Run the UI

```bash
python ui.py
# Opens at http://localhost:7860
```

Or run the API:

```bash
uvicorn api:app --reload
# API at http://localhost:8000
# Docs at http://localhost:8000/docs
```

---

## API reference

### `POST /chat`

```json
{
  "question": "What projects have you worked on?",
  "chat_history": []
}
```

Response:

```json
{
  "answer": "...",
  "intent": "project",
  "grounded": true,
  "sources": ["projects.md"]
}
```

---

## Deployment

### Hugging Face Spaces (free)

1. Create a new Space with the **Gradio** SDK.
2. Push this repo to the Space.
3. Add your API key as a Space secret.
4. The Space runs `ui.py` automatically.

### Render (free tier)

1. Connect your GitHub repo.
2. Set start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
3. Add environment variables in the Render dashboard.

---

## Project structure

```
career-digital-twin/
├── docs/                  # Your markdown documents (replace with your own)
│   ├── cv.md
│   ├── bio.md
│   ├── projects.md
│   └── faq.md
├── ingest.py              # Chunk, embed, store in ChromaDB
├── agent.py               # LangGraph agent (4 nodes)
├── api.py                 # FastAPI REST API
├── ui.py                  # Gradio chat interface
├── config.yaml            # LLM, embedding, chunking settings
├── .env.example           # Environment variable template
├── requirements.txt
└── README.md
```

---

## Supported providers

| Component | Options |
|---|---|
| LLM | Groq (Llama 3.3), OpenAI (GPT-4o), Ollama (local) |
| Embeddings | Ollama (nomic-embed-text), OpenAI (text-embedding-3-small) |
| Vector store | ChromaDB (local) |
| UI | Gradio |
| API | FastAPI |

---

## License

MIT
