import html
import re
from pathlib import Path
from urllib.parse import urljoin

import requests
import streamlit as st
import rag_v2
from v2 import REFUSAL, VISION


st.set_page_config(page_title="Knowledge Assistant", page_icon="📚", layout="centered")

def web_search(query, max_results=5):
    """
    Free web-search fallback using DuckDuckGo HTML/Lite.
    No API key is required.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0 Safari/537.36"
        )
    }

    endpoints = [
        "https://html.duckduckgo.com/html/",
        "https://lite.duckduckgo.com/lite/",
    ]

    for url in endpoints:
        try:
            response = requests.get(
                url,
                params={"q": query},
                headers=headers,
                timeout=10,
            )
            response.raise_for_status()
            page = response.text

            patterns = [
                # DDG HTML: attribute order can vary.
                r'<a[^>]*class=["\'][^"\']*result__a[^"\']*["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                r'<a[^>]*href=["\']([^"\']+)["\'][^>]*class=["\'][^"\']*result__a[^"\']*["\'][^>]*>(.*?)</a>',
                # DDG Lite uses result-link in some responses.
                r'<a[^>]*class=["\'][^"\']*result-link[^"\']*["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                r'<a[^>]*href=["\']([^"\']+)["\'][^>]*class=["\'][^"\']*result-link[^"\']*["\'][^>]*>(.*?)</a>',
            ]

            results = []

            for pattern in patterns:
                for match in re.finditer(pattern, page, re.I | re.S):
                    href = html.unescape(match.group(1))
                    title = re.sub(r"<.*?>", "", match.group(2))
                    title = html.unescape(title).strip()

                    if href.startswith("//"):
                        href = "https:" + href
                    if not href.startswith("http"):
                        href = urljoin("https://duckduckgo.com/", href)

                    if not title or not href:
                        continue

                    if not any(x["url"] == href for x in results):
                        results.append({"title": title, "url": href})

                    if len(results) >= max_results:
                        return results

            if results:
                return results

        except Exception:
            continue

    return []



def show_answer(result):
    st.markdown(result["answer"])
    for citation in result.get("citations", []):
        st.caption(f"{citation['source']} · page {citation['page']}")
    if result.get("web_results"):
        st.caption("Related web results")
        for link in result["web_results"]:
            st.link_button(link["title"], link["url"])


st.title("Knowledge Assistant")
st.caption("Ask about text, figures and tables in your PDFs.")
uploads = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
pending = {}
if uploads and st.button("Add PDFs", type="primary"):
    pending = {Path(f.name).name: f.getvalue() for f in uploads}
    if len(pending) != len(uploads):
        st.error("Choose distinct filenames for the PDFs in this upload.")
        st.stop()

with st.sidebar:
    st.subheader("Document library")
    online = st.toggle("Search the web if PDFs lack an answer", value=False,
                       help="Sends the question to an external search service.")
    rebuild = st.button("Rebuild document index", help="Repeat extraction, OCR and embedding for all PDFs.")
    if VISION:
        st.caption(f"Vision model · {VISION}")
    st.caption("RAG V2")

try:
    with st.spinner("Opening document library…"):
        progress = st.empty()
        state = rag_v2.init(uploads=pending, rebuild=rebuild, status=progress.text)
        progress.empty()
except Exception as exc:
    st.error(f"Could not open the document library. {exc}")
    st.stop()
if pending:
    st.success(f"Indexed {len(pending)} PDF(s).")
with st.expander(f"Indexed PDFs ({len(state['documents'])})"):
    for doc in state["documents"].values():
        st.write(doc["source"])
        st.caption(f"{doc['pages']} pages · {len(doc['tables'])} tables · {len(doc['children'])} chunks")
        for warning in doc["warnings"]:
            st.warning(warning)

history = st.session_state.setdefault("v2_messages", [])
for message in history:
    with st.chat_message(message["role"]):
        if message["role"]=="assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("Ask a question about your PDFs…", disabled=not state["records"])
if question and question.strip():
    with st.chat_message("user"):
        st.markdown(question)
    history.append(dict(role="user", content=question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs…"):
                result = rag_v2.ask_question(question)
                reply = dict(role="assistant", answer=result["answer"], citations=result["citations"])
                if online and result["answer"] == REFUSAL:
                    reply["web_results"] = web_search(question)
            show_answer(reply)
            history.append(reply)
        except Exception as exc:
            st.error(f"Could not answer the question. {exc}")
