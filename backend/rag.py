"""RAG engine powered by pure-NumPy TF-IDF cosine retrieval and Groq API generation.

Why pure-NumPy TF-IDF for retrieval?
- Groq specializes in ultra-fast LLM inference and does not host first-party
  dense embedding models as part of its core active catalog.
- TF-IDF (unigrams + bigrams, sublinear TF, smoothed IDF, L2-normalized cosine
  similarity) runs in milliseconds using only NumPy — zero extra API keys,
  zero heavy PyTorch downloads, and instant startup on Railway's free tier.

Documents live in memory; starter SOPs in backend/data/ reload on every restart.
"""
import math
import os
import re
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of",
        "to", "in", "on", "at", "by", "with", "from", "as", "into", "is", "are",
        "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
        "those", "what", "when", "where", "which", "who", "whom", "how", "why",
        "do", "does", "did", "can", "could", "should", "would", "will", "shall",
        "may", "might", "must", "have", "has", "had", "not", "no", "all", "any",
        "each", "per", "about", "after", "before", "during", "over", "under",
        "above", "below", "between", "such", "than", "too", "very", "also", "only",
    }
)

SYSTEM_PROMPT = (
    "You are a Civil Construction Project Management Assistant. "
    "Answer the user's question using ONLY the provided context passages. "
    'If the answer is not in the context, reply exactly: "I don\'t know based on the documents I have." '
    "Keep the answer clear, concise, and practical for site engineers and project managers. "
    "Always mention which document title(s) the answer came from."
)

PROMPT_TEMPLATE = """Context:
{context}

Question: {question}
Answer:"""


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping chunks of roughly `chunk_words` words."""
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def tokenize(text: str) -> list[str]:
    """Extract informative unigrams and bigrams while keeping technical terms/numbers."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", text.lower())
    unigrams = [t for t in raw_tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


class RAGStore:
    def __init__(self):
        self.chunks: list[dict] = []  # each item: {"title": ..., "text": ...}
        self.vectors: np.ndarray | None = None  # normalized TF-IDF matrix (N x V)
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None

    # ---------- indexing & retrieval (pure NumPy TF-IDF) ----------
    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.vectors = None
            self._vocab = {}
            self._idf = None
            return

        tokenized_docs = [tokenize(f"{c['title'].replace('-', ' ')} {c['text']}") for c in self.chunks]
        df: Counter[str] = Counter()
        for toks in tokenized_docs:
            df.update(set(toks))

        self._vocab = {term: idx for idx, term in enumerate(sorted(df))}
        n_docs = len(tokenized_docs)
        n_terms = len(self._vocab)

        # Smoothed IDF: log((1 + N) / (1 + df)) + 1
        idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0
        self._idf = idf

        mat = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row, toks in enumerate(tokenized_docs):
            counts = Counter(toks)
            for term, tf in counts.items():
                col = self._vocab[term]
                mat[row, col] = (1.0 + math.log(tf)) * idf[col]

        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        self.vectors = mat / norms

    def _vectorize_query(self, question: str) -> np.ndarray | None:
        if self._idf is None or not self._vocab:
            return None
        toks = tokenize(question)
        counts = Counter(t for t in toks if t in self._vocab)
        if not counts:
            return None
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        for term, tf in counts.items():
            col = self._vocab[term]
            vec[col] = (1.0 + math.log(tf)) * self._idf[col]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            return None
        return vec / norm

    # ---------- Groq LLM generation ----------
    def generate(self, prompt: str) -> str:
        """Generate a grounded answer using Groq's OpenAI-compatible Chat Completions API."""
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to backend/.env (or Railway Variables)."
            )
        chat_model = os.getenv("CHAT_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
        payload = {
            "model": chat_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        response = httpx.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=30.0)
        if response.status_code != 200:
            raise RuntimeError(
                f"Groq API error {response.status_code}: {response.text[:300]}"
            )
        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content") or ""
        return content.strip()

    # ---------- document management ----------
    def add_document(self, title: str, text: str) -> int:
        pieces = chunk_text(text)
        if not pieces:
            return 0
        self.remove_document(title, rebuild=False)
        self.chunks.extend({"title": title, "text": p} for p in pieces)
        self._rebuild_index()
        return len(pieces)

    def remove_document(self, title: str, rebuild: bool = True) -> bool:
        keep = [i for i, c in enumerate(self.chunks) if c["title"] != title]
        if len(keep) == len(self.chunks):
            return False
        self.chunks = [self.chunks[i] for i in keep]
        if rebuild:
            self._rebuild_index()
        return True

    def list_documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c["title"]] = counts.get(c["title"], 0) + 1
        return [{"title": t, "chunks": n} for t, n in counts.items()]

    def load_folder(self, folder: str | Path = "data") -> int:
        """Load every .txt and .md file from the folder at startup."""
        data_dir = DEFAULT_DATA_DIR if str(folder) == "data" else Path(folder)
        if not data_dir.exists():
            return 0
        total = 0
        for path in sorted(data_dir.glob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                pieces = chunk_text(path.read_text(encoding="utf-8"))
                if pieces:
                    self.remove_document(path.stem, rebuild=False)
                    self.chunks.extend({"title": path.stem, "text": p} for p in pieces)
                    total += len(pieces)
        self._rebuild_index()
        return total

    # ---------- retrieval + generation ----------
    def search(self, question: str, top_k: int = 3) -> list[dict]:
        if self.vectors is None or not self.chunks:
            return []
        q = self._vectorize_query(question)
        if q is None:
            return []
        scores = self.vectors @ q  # cosine similarity since all vectors are unit length
        best = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in best:
            score = float(scores[i])
            if score <= 0.0:
                continue
            results.append({**self.chunks[i], "score": round(score, 4)})
        return results

    def answer(self, question: str, top_k: int = 3) -> tuple[str, list[dict]]:
        if not self.chunks:
            return "No documents are loaded yet. Add one with POST /documents first.", []
        sources = self.search(question, top_k)
        if not sources:
            return "I don't know based on the documents I have.", []
        context = "\n\n".join(f"[{s['title']}] {s['text']}" for s in sources)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        answer = self.generate(prompt)
        return answer, sources
