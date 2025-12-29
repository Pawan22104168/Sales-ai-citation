from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import uuid, os, json, math, time, requests
from urllib.parse import quote

import pdfplumber
from sentence_transformers import SentenceTransformer

# ================= CONFIG =================
BASE_URL = "http://127.0.0.1:8000"
UPLOAD_DIR = "uploads"
STORAGE_DIR = "storage"

CHUNKS_FILE = f"{STORAGE_DIR}/chunks.json"
EMBEDDINGS_FILE = f"{STORAGE_DIR}/embeddings.json"
SESSIONS_FILE = f"{STORAGE_DIR}/sessions.json"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:latest"

SESSION_TTL_SECONDS = 600

# ================= APP =================
app = FastAPI()
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)

for f in [CHUNKS_FILE, EMBEDDINGS_FILE, SESSIONS_FILE]:
    if not os.path.exists(f):
        with open(f, "w") as fp:
            json.dump([], fp)

app.mount("/static", StaticFiles(directory="static"), name="static")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ================= UTIL =================
def load_json(p):
    if not os.path.exists(p):
        return []
    with open(p, "r") as f:
        return json.load(f)

def save_json(p, d):
    with open(p, "w") as f:
        json.dump(d, f, indent=2)

def cosine(a, b):
    return sum(x*y for x, y in zip(a, b)) / (
        math.sqrt(sum(x*x for x in a)) *
        math.sqrt(sum(y*y for y in b)) + 1e-9
    )

# ================= SESSION =================
def create_session():
    sid = str(uuid.uuid4())
    sessions = load_json(SESSIONS_FILE)
    sessions.append({
        "session_id": sid,
        "expires_at": time.time() + SESSION_TTL_SECONDS
    })
    save_json(SESSIONS_FILE, sessions)
    return sid

def validate_session(session_id):
    now = time.time()
    sessions = load_json(SESSIONS_FILE)
    for s in sessions:
        if s["session_id"] == session_id:
            if s["expires_at"] < now:
                return False
            s["expires_at"] = now + SESSION_TTL_SECONDS
            save_json(SESSIONS_FILE, sessions)
            return True
    return False

# ================= HEADER DETECTION =================
def is_header(text):
    if len(text.split()) > 3:
        return False
    if text.endswith((".", ",", ":")):
        return False
    return text.isupper() or text.istitle()

# ================= LAYOUT-AWARE INGEST (LINE LEVEL) =================
def extract_pdf(path, doc_id, filename):
    chunks = []

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(use_text_flow=True, keep_blank_chars=False)
            if not words:
                continue

            # group words into lines
            lines = []
            for w in words:
                for line in lines:
                    if abs(line["top"] - w["top"]) < 4:
                        line["words"].append(w)
                        break
                else:
                    lines.append({"top": w["top"], "words": [w]})

            lines = sorted(lines, key=lambda x: x["top"])

            blocks = []
            current = None

            for line in lines:
                text = " ".join(w["text"] for w in line["words"]).strip()
                if not text:
                    continue

                if is_header(text):
                    if current:
                        blocks.append(current)
                    current = {"header": text, "lines": [line]}
                else:
                    if current:
                        current["lines"].append(line)
                    else:
                        current = {"header": None, "lines": [line]}

            if current:
                blocks.append(current)

            for idx, block in enumerate(blocks):
                line_entries = []

                for ln in block["lines"]:
                    ws = ln["words"]
                    lx0 = min(w["x0"] for w in ws)
                    lx1 = max(w["x1"] for w in ws)
                    ltop = min(w["top"] for w in ws)
                    lbottom = max(w["bottom"] for w in ws)

                    line_entries.append({
                        "text": " ".join(w["text"] for w in ws),
                        "bbox": [lx0, ltop, lx1, lbottom]
                    })

                all_words = [w for ln in block["lines"] for w in ln["words"]]
                cx0 = min(w["x0"] for w in all_words)
                cx1 = max(w["x1"] for w in all_words)
                ctop = min(w["top"] for w in all_words)
                cbottom = max(w["bottom"] for w in all_words)

                body_text = " ".join(l["text"] for l in line_entries)
                chunk_text = f"{block['header']}: {body_text}" if block["header"] else body_text

                chunks.append({
                    "doc_id": doc_id,
                    "file_name": filename,
                    "chunk_id": f"{doc_id}-p{page_num}-b{idx}",
                    "chunk_text": chunk_text.strip(),
                    "lines": line_entries,   # 🔑 KEY FIX
                    "native_location_metadata": {
                        "page": page_num,
                        "bbox": [cx0, ctop, cx1, cbottom]
                    }
                })

    return chunks

# ================= INGEST =================
@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    path = f"{UPLOAD_DIR}/{file.filename}"
    with open(path, "wb") as f:
        f.write(await file.read())

    doc_id = f"doc-{uuid.uuid4()}"
    chunks = extract_pdf(path, doc_id, file.filename)

    all_chunks = load_json(CHUNKS_FILE)
    all_chunks.extend(chunks)
    save_json(CHUNKS_FILE, all_chunks)

    return {"doc_id": doc_id, "chunks": len(chunks)}

# ================= EMBED =================
@app.post("/embed")
def embed():
    chunks = load_json(CHUNKS_FILE)
    embeddings = load_json(EMBEDDINGS_FILE)
    existing = {e["chunk_id"] for e in embeddings}

    for c in chunks:
        if c["chunk_id"] in existing:
            continue
        embeddings.append({
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "embedding": embedding_model.encode(c["chunk_text"]).tolist()
        })

    save_json(EMBEDDINGS_FILE, embeddings)
    return {"total_embeddings": len(embeddings)}

# ================= ASK (LINE-LEVEL CITATION) =================
@app.post("/ask")
def ask(query: str, doc_id: str, top_k: int = 5):
    session_id = create_session()

    q_vec = embedding_model.encode(query).tolist()
    embeddings = load_json(EMBEDDINGS_FILE)
    chunks = load_json(CHUNKS_FILE)
    lookup = {c["chunk_id"]: c for c in chunks}

    scored = [
        (cosine(q_vec, e["embedding"]), e["chunk_id"])
        for e in embeddings if e["doc_id"] == doc_id
    ]
    top = sorted(scored, reverse=True)[:top_k]

    retrieved_chunks = []
    for score, cid in top:
        meta = lookup[cid]["native_location_metadata"]
        retrieved_chunks.append({
            "chunk_id": cid,
            "similarity": round(score, 4),
            "page": meta["page"],
            "bbox": meta["bbox"],
            "chunk_text": lookup[cid]["chunk_text"]
        })

    context = "\n\n".join(lookup[cid]["chunk_text"] for _, cid in top)

    prompt = f"""
Answer using ONLY the context below.
If the answer is not present, say "Not mentioned".

Context:
{context}

Question:
{query}
"""

    resp = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    )

    answer = resp.json().get("response", "").strip()
    if not answer or "not mentioned" in answer.lower():
        return {
            "session_id": session_id,
            "answer": "Not mentioned",
            "retrieved_chunks": retrieved_chunks,
            "citations": []
        }

    answer_vec = embedding_model.encode(answer).tolist()

    best_line = None
    best_score = -1
    best_chunk = None

    for _, cid in top:
        chunk = lookup[cid]
        for line in chunk["lines"]:
            score = cosine(
                answer_vec,
                embedding_model.encode(line["text"]).tolist()
            )
            if score > best_score:
                best_score = score
                best_line = line
                best_chunk = chunk

    page = best_chunk["native_location_metadata"]["page"]
    x0, y0, x1, y1 = best_line["bbox"]

    citation = {
        "viewer_url": (
            f"{BASE_URL}/viewer/app?"
            f"file={quote(best_chunk['file_name'])}"
            f"&page={page}"
            f"&x0={x0}&y0={y0}&x1={x1}&y1={y1}"
            f"&highlight=true"
            f"&session_id={session_id}"
        )
    }

    return {
        "session_id": session_id,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "citations": [citation]
    }

# ================= VIEWER =================
@app.get("/viewer/app", response_class=HTMLResponse)
def viewer_app():
    return open("viewer.html", encoding="utf-8").read()

@app.get("/viewer/pdf")
def viewer_pdf(file: str, session_id: str):
    if not validate_session(session_id):
        raise HTTPException(403)
    return FileResponse(f"{UPLOAD_DIR}/{file}", media_type="application/pdf")
