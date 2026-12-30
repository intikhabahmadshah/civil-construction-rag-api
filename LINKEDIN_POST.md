# LinkedIn Post (Ready to Publish)

> Attach `submission-assets/live-frontend-demo.png` (live screenshot of the deployed frontend answering an IPC retention question with sources) when publishing on LinkedIn!

---

I built a **Civil Construction Project Management RAG Assistant** — a deployed AI web app that answers site engineering and project management questions directly from construction SOP documents, with exact source citations.

**The problem:** On active construction sites, engineers and PMs constantly look up concrete curing times, PPE/Permit-to-Work thresholds, IPC retention rules, RFI response SLAs, and snag-list deadlines scattered across long PDF manuals. Guessing or searching manually wastes time and increases rework risk.

**How it works:** Five structured construction SOP manuals (QA/QC, HSE safety, FIDIC/PEC contracts & IPCs, scheduling/RFIs, and handover closeout) are split into overlapping chunks and indexed with pure-NumPy TF-IDF (unigrams + bigrams, cosine similarity) — so retrieval is instant with zero heavy ML footprint. When you ask a question, the FastAPI backend retrieves the top matching chunks and sends them to the Groq API (`openai/gpt-oss-120b`) for ultra-fast grounded answers — refusing to hallucinate if the answer isn't in the documents. Every response cites the source document and similarity score. You can also upload new `.txt`, `.md`, or `.pdf` memos right from the browser.

**Tech stack:**
- Backend: Python, FastAPI, Pydantic, Uvicorn
- AI & Retrieval: Groq API (`openai/gpt-oss-120b` via `httpx`), pure-NumPy TF-IDF cosine-similarity search, `pypdf`
- Frontend: Responsive HTML, CSS, JavaScript (`fetch`)
- Testing: `pytest` (14 automated offline tests) & Postman (8-request collection)
- Deployment: Railway (API) and Vercel (frontend)

**What I learned:** Because Groq focuses on ultra-fast LLM inference rather than hosting embedding models, pairing pure-NumPy TF-IDF retrieval with Groq keeps Railway deployments tiny, fast, and reliable. Mocking the LLM call in `pytest` also lets you verify validation rules (`422`), file upload guards (`400`/`413`), out-of-scope refusals, and failure handling (`502`) instantaneously without spending API quota.

Try the live app: https://civil-construction-rag-api-frontend.vercel.app
API Swagger docs: https://civil-construction-rag-api-production.up.railway.app/docs
Source code: https://github.com/intikhabahmadshah/civil-construction-rag-api

Built during the AI Engineering Bootcamp at @atomcamp (PSEB Tech Destination).

#FastAPI #RAG #CivilEngineering #ConstructionManagement #GenerativeAI #Python #AIEngineering
