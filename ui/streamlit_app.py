"""GroundedRAG — Streamlit demo. Deployable to Streamlit Cloud / HF Spaces.

    pip install -r requirements-ui.txt
    streamlit run ui/streamlit_app.py

Builds the pipeline in-process (cached). First load downloads SciFact and embeds
the corpus (~1-2 min); subsequent queries are instant.
"""

from __future__ import annotations

import streamlit as st

from grounded_rag.config import get_config, get_settings
from grounded_rag.rag.pipeline import RAGPipeline, build_pipeline

st.set_page_config(page_title="GroundedRAG", page_icon="🔬", layout="centered")

st.markdown(
    """
    <style>
      .stApp { max-width: 860px; margin: 0 auto; }
      .evidence { background:#0e1117; border:1px solid #2a2f3a; border-radius:10px;
                  padding:12px 16px; margin:8px 0; }
      .score { color:#4ea1ff; font-weight:600; font-variant-numeric:tabular-nums; }
      .badge-ok { background:#123d1f; color:#4ade80; padding:2px 10px; border-radius:999px; }
      .badge-no { background:#3d1212; color:#f87171; padding:2px 10px; border-radius:999px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Building index (downloads SciFact + embeds 5k abstracts)…")
def _pipeline() -> RAGPipeline:
    return build_pipeline(get_config(), get_settings())


st.title("🔬 GroundedRAG")
st.caption(
    "Ask a scientific claim. Answers are grounded in retrieved abstracts with inline "
    "citations — and the system refuses when the evidence is too weak."
)

question = st.text_input(
    "Scientific claim or question",
    value="Vitamin D supplementation reduces the risk of respiratory infections.",
)

if st.button("Answer", type="primary") and question.strip():
    pipeline = _pipeline()
    with st.spinner("Retrieving evidence and generating…"):
        result = pipeline.answer(question)

    badge = (
        '<span class="badge-ok">grounded</span>'
        if result.sufficient
        else '<span class="badge-no">insufficient evidence</span>'
    )
    st.markdown(f"**Answer** {badge}", unsafe_allow_html=True)
    st.write(result.answer)
    if result.invalid_citations:
        st.warning(f"Model cited non-existent sources: {result.invalid_citations}")

    st.markdown("**Evidence**")
    for i, doc in enumerate(result.contexts, start=1):
        st.markdown(
            f'<div class="evidence"><span class="score">[{i}] {doc.score:.3f}</span> '
            f"&nbsp; <b>{doc.title}</b><br/>{doc.text[:400]}…</div>",
            unsafe_allow_html=True,
        )
