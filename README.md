# Civil Construction Project Management — RAG API

A full-stack Retrieval-Augmented Generation (RAG) API and web assistant for **Civil Construction Project Management**. Site engineers, QA/QC leads, and project managers can ask questions across construction SOPs and receive concise, grounded answers with exact source citations and cosine-similarity scores.

- **Author:** Intikhab Ahmad Shah (`TRN-2026-000059`)
- **Program:** PSEB Tech Destination — AI Engineering Bootcamp (@atomcamp)
- **Live Frontend:** https://civil-construction-rag-api-frontend.vercel.app
- **Live API Docs:** https://civil-construction-rag-api-production.up.railway.app/docs

> Note: All documents in `backend/data/` are fictional sample SOPs prepared for demonstration purposes only (no private or client data).

---

## Knowledge Base Included (`backend/data/`)

| File | Topics Covered |
|---|---|
| `concrete-and-rebar-qa-qc.md` | Mix grades (C20–C40), slump tolerance, cube sampling, curing durations, formwork stripping, rebar cover & lap length |
| `site-safety-and-hse-policy.md` | Mandatory PPE, Permit-to-Work (PTW), excavation & scaffolding tags, toolbox talks, heat stress, incident reporting |
| `contract-ipc-and-variations.md` | IPC certification & payment cycle, 5% retention, performance security, advance recovery, Variation Order thresholds, EoT & delay damages |
| `scheduling-rfi-and-site-operations.md` | Working hours, Daily Site Log, Primavera/CPM look-ahead, RFI/MIR/WIR SLAs, weather & wind crane shutdown rules |
| `snag-list-handover-and-closeout.md` | MEP pre-commissioning tests, Snag List categories (A/B/C), TOC closeout package, As-Builts, DNP, Final Account |

---

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic v2, Uvicorn
- **AI / Generation:** Groq API (`openai/gpt-oss-120b` via OpenAI-compatible Chat Completions endpoint over `httpx`; configurable to `openai/gpt-oss-20b` or `qwen/qwen3.8-27b`)
- **Retrieval:** Pure-NumPy TF-IDF vectorizer (unigrams + bigrams, sublinear TF, smoothed IDF, L2-normalized cosine similarity — zero external embedding key or heavy PyTorch dependency)
- **Document Parsing:** `pypdf` (for `.pdf` uploads), UTF-8 text/markdown ingestion
- **Frontend:** Single-page HTML, CSS, JavaScript (`fetch`) — zero build step, mobile responsive
- **Testing:** `pytest` (14 automated offline tests with mocked LLM call) & Postman collection (8 requests)
- **Deployment:** Railway (FastAPI backend) + Vercel or Netlify (static frontend)

---

## Project Structure

```text
civil-construction-rag-api/
├── backend/
│   ├── data/
│   │   ├── concrete-and-rebar-qa-qc.md
│   │   ├── contract-ipc-and-variations.md
│   │   ├── scheduling-rfi-and-site-operations.md
│   │   ├── site-safety-and-hse-policy.md
│   │   └── snag-list-handover-and-closeout.md
│   ├── tests/
│   │   └── test_api.py
│   ├── .env.example
│   ├── main.py
│   ├── rag.py
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── schemas.py
├── frontend/
│   └── index.html
├── .gitignore
├── Civil-Construction-RAG-API.postman_collection.json
├── LINKEDIN_POST.md
├── README.md
├── Run_App.bat
└── Run_Tests.bat
```

---

## Run Locally

### Quick Start (Windows `.bat` files)
- Double-click **`Run_App.bat`** to verify `venv`/`.env`, start the FastAPI server, wait for `/health`, and open both `/docs` and `frontend/index.html`.
- Double-click **`Run_Tests.bat`** to run all 14 offline `pytest` tests.

### Manual Start

```bash
cd backend
python -m venv venv
# Windows PowerShell/CMD:
venv\Scripts\activate
# Mac/Linux:
# source venv/bin/activate

pip install -r requirements-dev.txt
copy .env.example .env      # Mac/Linux: cp .env.example .env
# Edit .env and add your real GROQ_API_KEY (never commit .env!)
```

Run automated tests (no API key needed):

```bash
pytest -v
```

Start the API server:

```bash
uvicorn main:app --reload
```

- Interactive Swagger docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health
- Frontend: open `frontend/index.html` directly in your browser

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service welcome message |
| `GET` | `/health` | Health status, loaded document count, chunk count, and `api_key_set` |
| `GET` | `/documents` | List all loaded document titles and chunk counts |
| `POST` | `/documents` | Add or replace a document from JSON `{ "title", "text" }` (`201`) |
| `POST` | `/upload` | Upload a `.txt`, `.md`, or `.pdf` file up to 2 MB (`201`) |
| `DELETE` | `/documents/{title}` | Delete a document by title (`200` or `404`) |
| `POST` | `/ask` | Ask a question `{ "question", "top_k" }` and receive grounded answer + sources |

---

## Deploy (Railway + Vercel/Netlify)

### 1. Backend on Railway
1. Create a new Railway project → **Deploy from GitHub repo** → select `civil-construction-rag-api`.
2. **Settings → Source → Root Directory:** `backend`
3. **Settings → Deploy → Custom Start Command:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```
4. **Variables:** add `GROQ_API_KEY` (and optionally `CHAT_MODEL`, `ALLOWED_ORIGINS`).
5. **Settings → Networking → Generate Domain** and verify `/health` and `/docs`.

### 2. Frontend on Vercel (or Netlify)
1. Update `const API_URL = "https://YOUR-RAILWAY-URL";` (no trailing slash) in `frontend/index.html`.
2. Commit and push to GitHub.
3. On **Vercel**: **Add New → Project** → import repo → **Root Directory:** `frontend` → **Framework Preset:** `Other` → **Deploy**.
   *(Or on **Netlify**: drag and drop the `frontend` folder onto `app.netlify.com/drop`.)*

### 3. Postman Bonus Test
1. Import `Civil-Construction-RAG-API.postman_collection.json` into Postman Desktop.
2. Open collection **Variables** and set `base_url` to your deployed Railway URL.
3. Click **Run collection** (uncheck step 4 unless selecting a test file) and take a screenshot of all green checks.

---

## Limitations

- Documents live in memory; starter files in `backend/data/` reload on restart, while API-added documents reset on redeploy.
- No authentication layer is included (keep sensitive or private project documents out of public deployments).
- Grounded answers depend strictly on retrieved chunks; out-of-scope questions intentionally return `"I don't know based on the documents I have."`
