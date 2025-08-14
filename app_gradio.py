import os
import re
import time
import gradio as gr
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer, util

from generator import AnswerGenerator
from utils import extract_text

# ---------------------------
# Global State
# ---------------------------
print("🔍 Loading embedding model: all-MiniLM-L6-v2")
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
DOCS: List[Dict] = []
EMBEDDINGS = None
HISTORY: List[Dict] = []

GEN = AnswerGenerator()

# ---------------------------
# Helpers
# ---------------------------
def _safe_path(p):
    return str(p)

def _chunk_paragraphs(text: str, max_len: int = 500) -> List[str]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks = []
    for b in blocks:
        if len(b) <= max_len:
            chunks.append(b)
        else:
            parts = re.split(r"(?<=[.!?])\s+", b)
            buf = ""
            for p in parts:
                if len(buf) + len(p) <= max_len:
                    buf = (buf + " " + p).strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = p
            if buf:
                chunks.append(buf)
    return chunks

def _build_corpus(filepaths: List[str]):
    global DOCS, EMBEDDINGS
    DOCS = []
    for fp in filepaths:
        try:
            text = extract_text(fp)
        except Exception as e:
            print(f"❌ Failed to read {fp}: {e}")
            continue
        if not text.strip():
            continue
        for para in _chunk_paragraphs(text):
            DOCS.append({"filename": os.path.basename(fp), "content": para})

    if not DOCS:
        EMBEDDINGS = None
        print("⚠ No text extracted.")
        return

    EMBEDDINGS = EMBED_MODEL.encode([d["content"] for d in DOCS], convert_to_tensor=True)
    print(f"📄 Indexed {len(DOCS)} paragraphs from {len(set(d['filename'] for d in DOCS))} file(s).")

def _retrieve(query: str, top_k: int = 4) -> List[Dict]:
    if not DOCS or EMBEDDINGS is None:
        return []
    q_emb = EMBED_MODEL.encode(query, convert_to_tensor=True)
    sims = util.cos_sim(q_emb, EMBEDDINGS)[0].cpu().numpy()
    idxs = sims.argsort()[::-1][:top_k]
    results = []
    for i in idxs:
        d = dict(DOCS[i])
        d["_score"] = float(sims[i])
        results.append(d)
    return results

def _accuracy(sources: List[Dict]) -> float:
    if not sources:
        return 0.0
    vals = [s.get("_score", 0.0) for s in sources]
    return round(float(np.mean(vals) * 100), 1)

def highlight_matches(text, query):
    query_terms = re.findall(r'\w+', query)
    for term in query_terms:
        pattern = re.compile(rf'({re.escape(term)})', re.IGNORECASE)
        text = pattern.sub(r"<mark style='background-color:yellow;'>\1</mark>", text)
    return text

def file_icon(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return f"🟥 {filename}"
    elif ext in [".docx", ".doc"]:
        return f"🟦 {filename}"
    elif ext == ".csv":
        return f"🟩 {filename}"
    elif ext == ".txt":
        return f"⬜ {filename}"
    else:
        return f"📄 {filename}"

def _format_sources(sources: List[Dict], query: str) -> str:
    if not sources:
        return "_No sources found._"
    out = []
    for s in sources:
        snippet = s["content"][:200] + "…" if len(s["content"]) > 200 else s["content"]
        snippet = highlight_matches(snippet, query)
        out.append(f"<b>{file_icon(s['filename'])}</b> (sim: {s['_score']:.2f})<br><small>{snippet}</small>")
    return "<br><br>".join(out)

def _history_buttons():
    if not HISTORY:
        return "No history yet."
    out = []
    for item in HISTORY[::-1]:
        out.append(f"<button onclick=\"navigator.clipboard.writeText('{item['q']}')\">🔄 {item['q']}</button>")
    return "\n".join(out)

# ---------------------------
# Gradio functions
# ---------------------------
def index_files(files):
    if not files:
        return "⚠ Please upload at least one file.", ""
    paths = [_safe_path(f) for f in files]
    _build_corpus(paths)
    if EMBEDDINGS is None:
        return "❌ No text extracted.", ""
    return f"✅ Indexed {len(DOCS)} chunks from {len(set(d['filename'] for d in DOCS))} file(s).", \
           "\n".join(sorted(set(file_icon(d['filename']) for d in DOCS)))

def ask_question(query):
    if not query.strip():
        yield "⚠ Please type a question.", "0.0", "_No sources_", _history_buttons()
        return
    if EMBEDDINGS is None:
        yield "⚠ Upload and index files first.", "0.0", "_No sources_", _history_buttons()
        return

    sources = _retrieve(query)
    context_docs = [{"filename": s["filename"], "content": s["content"]} for s in sources]
    try:
        answer, _ = GEN.generate_answer(query, context_docs)
    except Exception as e:
        answer = f"❌ Model error: {e}"

    score = _accuracy(sources)
    sources_md = _format_sources(sources, query)

    HISTORY.append({"q": query, "a": answer, "score": score, "sources": sources_md})
    if len(HISTORY) > 10:
        del HISTORY[:-10]

    typed = ""
    for word in answer.split():
        typed += word + " "
        yield typed, str(score), sources_md, _history_buttons()
        time.sleep(0.03)

# ---------------------------
# UI
# ---------------------------
with gr.Blocks(css="""
    body {background-color: #121212; color: #EAEAEA; font-family: Arial, sans-serif;}
    h1, h2, h3 {color: #00FFB2;}
    .status {color: #FFD700; font-weight: bold;}
    .answer-box {background: #1E1E1E; color: #FFFFFF; border-radius: 8px; padding: 10px;}
    .history-box {background: #1E1E1E; color: #AAAAAA; border-radius: 8px; padding: 10px; max-height: 300px; overflow-y: auto;}
""", title="📚 AI Document Q&A") as demo:

    gr.Markdown("# 🤖 AI Document Q&A System\nUpload 📄 Ask ❓ Get Answers 💡")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📤 Upload & Index")
            file_upload = gr.File(file_count="multiple", type="filepath")
            index_btn = gr.Button("🚀 Index Files")
            index_status = gr.Textbox(label="Status", elem_classes=["status"])
            indexed_files = gr.Textbox(label="Indexed Files", lines=6)

        with gr.Column():
            gr.Markdown("### ❓ Ask")
            query = gr.Textbox(label="Question", placeholder="e.g., Use of predictive analytics in sports")
            ask_btn = gr.Button("💡 Get Answer")
            answer_box = gr.Textbox(label="Answer", lines=6, elem_classes=["answer-box"])
            accuracy_box = gr.Textbox(label="Accuracy")
            sources_md = gr.HTML()

    with gr.Row():
        gr.Markdown("### 📜 Previous Q&A (Click to copy)")

    history_box = gr.HTML(elem_classes=["history-box"])

    index_btn.click(index_files, inputs=[file_upload], outputs=[index_status, indexed_files])
    ask_btn.click(ask_question, inputs=[query], outputs=[answer_box, accuracy_box, sources_md, history_box])
    query.submit(ask_question, inputs=[query], outputs=[answer_box, accuracy_box, sources_md, history_box])

if __name__ == "__main__":
    demo.launch()
