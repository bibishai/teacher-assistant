import json
import os

import faiss
import google.generativeai as genai
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Teaching Assistant", page_icon="🎓", layout="centered")

INDEX_PATH = "faiss.index"
CHUNKS_PATH = "chunks.json"
MODEL_NAME = "gemini-2.0-flash"  # change to gemini-2.5-flash if not found


def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


# ---------- optional password gate (set APP_PASSWORD in secrets) ----------
APP_PASSWORD = get_secret("APP_PASSWORD")
if APP_PASSWORD:
    if "authed" not in st.session_state:
        st.session_state.authed = False
    if not st.session_state.authed:
        st.title("🎓 Teaching Assistant")
        pw = st.text_input("Password", type="password")
        if st.button("Login"):
            if pw == APP_PASSWORD:
                st.session_state.authed = True
                st.rerun()
            else:
                st.error("Wrong password")
        st.stop()

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY is missing. Add it in the app's Secrets.")
    st.stop()
genai.configure(api_key=api_key)


@st.cache_resource(show_spinner="Loading course knowledge base...")
def load_resources():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    llm = genai.GenerativeModel(MODEL_NAME)
    return index, chunks, embedder, llm


index, chunks, embedder, llm = load_resources()

SYSTEM = (
    "You are a friendly teaching assistant for a university course. "
    "Answer students' questions using ONLY the course material in the context. "
    "Explain clearly and simply, with short steps or examples when helpful. "
    "If the answer is not in the context, say: "
    "\"I could not find this in the course material. Please ask your teacher.\" "
    "Never invent facts, marks, or attendance details."
)


def answer(query, k, history):
    q = embedder.encode([query]).astype(np.float32)
    _, idx = index.search(q, k)
    retrieved = [chunks[i] for i in idx[0] if i != -1]
    context = "\n\n".join(retrieved)
    convo = "\n".join(f"{r}: {t}" for r, t in history[-6:])
    prompt = (
        f"{SYSTEM}\n\nContext:\n{context}\n\n"
        f"Recent conversation:\n{convo}\n\nStudent question: {query}"
    )
    try:
        return llm.generate_content(prompt).text, retrieved
    except Exception as e:
        return f"Sorry, something went wrong: {e}", retrieved


# ---------- UI ----------
st.title("🎓 Teaching Assistant")
st.caption("Ask questions about the course material (slides, assignments, quizzes, papers).")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Passages to retrieve", 2, 10, 5)
    show_sources = st.checkbox("Show sources", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.caption("Answers come only from the uploaded course files.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [(m["role"], m["content"]) for m in st.session_state.messages[:-1]]
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply, sources = answer(prompt, k, history)
        st.markdown(reply)
        if show_sources:
            with st.expander("Sources"):
                for s in sources:
                    st.text(s[:400])
    st.session_state.messages.append({"role": "assistant", "content": reply})
