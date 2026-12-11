# 🎯 Resume Analyzer & Job Matcher

[![tests](https://github.com/Harshitha-CM/resume-job-matcher/actions/workflows/tests.yml/badge.svg)](https://github.com/Harshitha-CM/resume-job-matcher/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12-blue) ![FAISS](https://img.shields.io/badge/retrieval-FAISS-informational) ![XGBoost](https://img.shields.io/badge/ranker-XGBoost-orange)

Paste a resume and a job description. The app **retrieves the resume evidence behind every requirement**, scores the overall fit with a **learned ranker**, and explains the result using **only the retrieved evidence**: no invented experience.

Runs **fully offline by default** (local TF-IDF embeddings + template explanations). Add an API key to switch on OpenAI embeddings and Claude/OpenAI explanations.

![Demo: fit score, grounded explanation and per-requirement evidence](docs/demo.png)

## How it works

```mermaid
flowchart LR
    R[Resume] --> C[Chunker<br/>one chunk per bullet]
    J[Job description] --> Q[Requirement extractor<br/>skips benefits / about-us]
    C --> E[Embedder<br/>TF-IDF · OpenAI · SBERT]
    Q --> E
    E --> F[(FAISS index<br/>cosine / inner product)]
    Q -- each requirement --> F
    F --> M[Top-k evidence per requirement<br/>+ skill-aware re-rank]
    S[Skill taxonomy<br/>aliases, 'X or Y' logic] --> M
    M --> X[Feature vector<br/>coverage · similarity · skill recall · years gap]
    X --> K[XGBoost ranker<br/>monotone constraints]
    K --> O[Fit score 0-100]
    M --> L[Grounded explainer<br/>Claude / OpenAI / template]
    O --> L
    L --> UI[Streamlit app · CLI]
```

1. **Parse**: resume lines become evidence chunks (long paragraphs are split with LangChain's recursive splitter). The JD is reduced to its requirement bullets, skipping sections such as benefits.
2. **Retrieve**: every requirement queries a FAISS index of resume chunks. Candidates are re-ranked so sentences containing the required skills beat bare skill lists.
3. **Decide coverage**: a requirement is covered by skill evidence or by semantic similarity. "LLM **or** RAG" needs only one. `data-quality` matches `data quality`.
4. **Score**: seven features feed an XGBoost classifier with **monotone constraints**, so more coverage, similarity, skill recall or experience can never lower the score.
5. **Explain**: an LLM sees only the retrieved evidence and is told not to invent anything. If the LLM call fails, a deterministic template takes over.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add -r requirements-llm.txt for Claude / OpenAI
streamlit run app.py                       # UI
python -m matcher.cli data/sample_resume.txt data/sample_jd_data_engineer.txt   # CLI
pytest                                     # 14 tests
```

Optional keys (copy `.env.example`): `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`. Docker: `docker build -t matcher . && docker run -p 8501:8501 matcher`.

Example (bundled, fictional sample data):

| Resume vs. job | Fit score | Missing skills |
|---|---|---|
| Data engineer → Senior Data Engineer | **94** | none |
| Data engineer → Product Designer | **~2** | Figma, Photoshop, UX design |

## Limitations (read this)

- **The ranker is trained on synthetic data.** `matcher/ranker.py` generates resume/JD pairs, runs them through the *real* retrieval pipeline to get features, and labels them from known skill overlap (plus 6% label noise). The reported ROC-AUC of ~0.94 is on that synthetic set and says nothing about real-world accuracy. To make it production-grade, replace `make_dataset` with real labelled pairs (e.g. recruiter decisions) and retrain with `python -m matcher.ranker`.
- The default TF-IDF embedder is lexical (skill aliases are normalized, but it won't catch deep paraphrases). Use `--embedder openai` or `sbert` for semantic matching.
- The skill taxonomy (`matcher/skills.py`) is hand-built and covers data/ML/web topics; extend it for other domains.
- Match scores are decision support, not a hiring decision. Do not use them to automatically reject candidates.

## Project layout

```
matcher/
  skills.py       skill taxonomy, extraction, normalization
  parsing.py      resume chunking, requirement extraction, years
  embeddings.py   TF-IDF / OpenAI / sentence-transformers (pluggable)
  retrieval.py    FAISS index + search
  pipeline.py     analysis: evidence, coverage, features
  ranker.py       XGBoost scorer + synthetic training
  explain.py      grounded LLM explanation with fallback
app.py            Streamlit UI        tests/   pytest suite        models/ranker.json   trained ranker
```
