"""Streamlit UI:  streamlit run app.py"""
from pathlib import Path
import streamlit as st
from matcher import match
from matcher.loaders import read_pdf_bytes
from matcher.skills import display_name

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Resume Analyzer & Job Matcher", page_icon="🎯", layout="wide")
st.title("🎯 Resume Analyzer & Job Matcher")
st.caption("RAG-style evidence retrieval (FAISS) + a learned fit ranker (XGBoost) + grounded explanations.")

with st.sidebar:
    st.header("Settings")
    embedder = st.selectbox("Embeddings", ["tfidf", "openai", "sbert"], help="tfidf runs locally with no key.")
    explain_with = st.selectbox("Explanation", ["none", "auto", "anthropic", "openai"], help="LLM providers need an API key in the environment.")
    if st.button("Load sample data"):
        st.session_state["resume"] = (DATA / "sample_resume.txt").read_text()
        st.session_state["jd"] = (DATA / "sample_jd_data_engineer.txt").read_text()

left, right = st.columns(2)
with left:
    up = st.file_uploader("Resume (PDF or txt)", type=["pdf", "txt", "md"])
    if up is not None:
        data = up.getvalue()
        st.session_state["resume"] = read_pdf_bytes(data) if up.name.lower().endswith(".pdf") else data.decode("utf-8", "ignore")
    resume = st.text_area("Resume text", key="resume", height=280)
with right:
    jd = st.text_area("Job description", key="jd", height=345)

if st.button("Analyze match", type="primary", disabled=not (resume.strip() and jd.strip())):
    try:
        with st.spinner("Retrieving evidence and scoring…"):
            r = match(resume, jd, embedder, explain_with)
    except Exception as e:
        st.error(str(e))
        st.stop()
    a = r.analysis
    c1, c2, c3 = st.columns(3)
    c1.metric("Fit score", f"{r.score:.0f} / 100")
    c2.metric("Requirements covered", f"{sum(m.covered for m in a.matches)} / {len(a.matches)}")
    c3.metric("Missing skills", len(a.missing_skills))
    st.progress(min(int(r.score), 100))
    st.subheader("Explanation")
    st.write(r.explanation)
    st.subheader("Requirement-by-requirement evidence")
    for m in a.matches:
        with st.expander(f"{'✅' if m.covered else '❌'}  {m.requirement}"):
            st.markdown(f"**Best resume evidence** (similarity {m.similarity:.2f})\n\n> {m.evidence or '—'}")
            if m.missing_skills:
                st.warning("Not found in resume: " + ", ".join(display_name(s) for s in m.missing_skills))
    st.subheader("Skills")
    s1, s2 = st.columns(2)
    s1.success("Matched: " + (", ".join(display_name(s) for s in a.matched_skills) or "—"))
    s2.error("Missing: " + (", ".join(display_name(s) for s in a.missing_skills) or "none"))
    with st.expander("Model features (what the ranker saw)"):
        st.json({k: round(v, 3) for k, v in a.features.items()})
