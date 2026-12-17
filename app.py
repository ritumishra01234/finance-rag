import os

import streamlit as st

import rag

st.set_page_config(page_title="Finance RAG Chatbot", page_icon="📊")
st.title("📊 Finance Document Q&A")
st.caption("Ask about annual reports, earnings releases or filings. Answers cite file and page.")


def get_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except FileNotFoundError:
        pass
    return os.getenv("GROQ_API_KEY")


@st.cache_resource(show_spinner="Indexing sample documents...")
def default_index():
    docs = rag.load_folder()
    return (rag.build_index(docs), sorted({d.metadata["source"] for d in docs})) if docs else (None, [])


with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Index uploads", disabled=not files):
        with st.spinner("Indexing..."):
            try:
                docs = rag.load_uploads(files)
                st.session_state.custom = (rag.build_index(docs), sorted({f.name for f in files}))
                st.session_state.messages = []
            except Exception as e:
                st.error(f"Could not index: {e}")
    k = st.slider("Passages retrieved", 2, 10, 5)
    index, names = st.session_state.get("custom") or default_index()
    st.write(f"**{len(names)} document(s) indexed**")
    for n in names:
        st.write(f"- {n}")
    if st.button("Clear chat"):
        st.session_state.messages = []


def show_sources(sources):
    with st.expander("Sources"):
        for i, source, page, text, cited in sources:
            st.markdown(f"**[{i}] {source}, page {page}**" + (" · cited" if cited else ""))
            st.text(text)


messages = st.session_state.setdefault("messages", [])
for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"].replace("$", "\\$"))
        if m.get("sources"):
            show_sources(m["sources"])

if q := st.chat_input("e.g. What was total revenue in FY2025?"):
    messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q.replace("$", "\\$"))
    with st.chat_message("assistant"):
        key = get_key()
        if index is None:
            st.warning("Upload and index at least one document first.")
        elif not key:
            st.error("GROQ_API_KEY is not set. See the README.")
        else:
            try:
                with st.spinner("Searching documents..."):
                    text, raw = rag.answer(index, q, k, key)
                srcs = [(i, d.metadata["source"], d.metadata["page"], d.page_content, c) for i, d, c in raw]
                st.markdown(text.replace("$", "\\$"))
                show_sources(srcs)
                messages.append({"role": "assistant", "content": text, "sources": srcs})
            except Exception as e:
                st.error(f"Request failed (you may have hit the free-tier rate limit): {e}")
