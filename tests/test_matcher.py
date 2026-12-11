from pathlib import Path
import numpy as np
import pytest
from matcher import analyze, match
from matcher.parsing import chunk_resume, extract_requirements, years_mentioned
from matcher.skills import extract_skills, canonicalize
from matcher.embeddings import TfidfEmbedder
from matcher.retrieval import ResumeIndex
from matcher.explain import explain, template_explanation

D = Path(__file__).resolve().parent.parent / "data"
RESUME = (D / "sample_resume.txt").read_text()
JD_DE = (D / "sample_jd_data_engineer.txt").read_text()
JD_DESIGN = (D / "sample_jd_designer.txt").read_text()


def test_skill_extraction_and_aliases():
    s = extract_skills("Built PySpark jobs on Databricks with k8s, Postgres and Go")
    assert {"spark", "databricks", "kubernetes", "postgresql", "golang"} <= s
    assert "golang" not in extract_skills("let's go to market")  # 'Go' is case-sensitive
    assert "skill_spark" in canonicalize("used PySpark")


def test_requirements_skip_benefits_section():
    reqs = extract_requirements(JD_DE)
    assert len(reqs) == 8
    assert not any("snacks" in r for r in reqs)


def test_prose_jd_falls_back_to_sentences():
    reqs = extract_requirements("We need someone with strong Python experience. You must know SQL well. Nice office though.")
    assert any("Python" in r for r in reqs)


def test_chunking_and_years():
    chunks = chunk_resume(RESUME)
    assert all(len(c) >= 15 for c in chunks) and not any(c.startswith("•") for c in chunks)
    assert years_mentioned(RESUME) == 5 and years_mentioned("no numbers here") == 0


def test_faiss_retrieval_returns_relevant_evidence():
    chunks = chunk_resume(RESUME)
    emb = TfidfEmbedder().fit(chunks + ["Airflow orchestration"])
    hits = ResumeIndex(chunks, emb).search(["Experience orchestrating workflows with Airflow"], k=2)[0]
    assert "Airflow" in hits[0].chunk and hits[0].score > hits[1].score


def test_analysis_evidence_and_gaps():
    a = analyze(RESUME, JD_DE)
    assert a.features["coverage"] >= 0.7
    assert "airflow" in a.matched_skills
    by_req = {m.requirement: m for m in a.matches}
    airflow = next(m for r, m in by_req.items() if "Airflow" in r)
    assert airflow.covered and "Airflow" in airflow.evidence


def test_relevant_job_scores_far_above_irrelevant_job():
    good, bad = match(RESUME, JD_DE, explain_with="none"), match(RESUME, JD_DESIGN, explain_with="none")
    assert good.score > 70 and bad.score < 30
    assert set(bad.analysis.missing_skills) >= {"figma", "photoshop"}


def test_score_is_monotone_in_coverage():
    from matcher.ranker import predict_score
    f = analyze(RESUME, JD_DE).features
    lo = predict_score({**f, "coverage": 0.1, "skill_recall": 0.1})
    hi = predict_score({**f, "coverage": 0.9, "skill_recall": 0.9})
    assert hi >= lo


def test_template_explanation_is_grounded():
    r = match(RESUME, JD_DESIGN, explain_with="none")
    assert "Figma" in r.explanation and "/100" in r.explanation


class _FakeAnthropic:
    class messages:
        captured = {}
        @staticmethod
        def create(**kw):
            _FakeAnthropic.messages.captured = kw
            class R: content = [type("B", (), {"text": " LLM says hi "})()]
            return R()


def test_llm_explanation_uses_only_retrieved_evidence_and_trims():
    a = analyze(RESUME, JD_DE)
    out = explain(a, 80.0, "anthropic", client=_FakeAnthropic())
    assert out == "LLM says hi"
    sent = _FakeAnthropic.messages.captured["messages"][0]["content"]
    assert "best_resume_evidence" in sent and "Airflow" in sent


def test_llm_failure_falls_back_to_template():
    class Boom:
        class messages:
            @staticmethod
            def create(**kw): raise RuntimeError("down")
    out = explain(analyze(RESUME, JD_DE), 80.0, "anthropic", client=Boom())
    assert "requirements are backed" in out and "unavailable" in out


def test_empty_inputs_raise_clear_errors():
    with pytest.raises(ValueError):
        analyze("", JD_DE)
    with pytest.raises(ValueError):
        analyze(RESUME, "")


def test_streamlit_app_smoke():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.session_state["resume"], at.session_state["jd"] = RESUME, JD_DE
    at.run()
    [b for b in at.button if b.label == "Analyze match"][0].click().run()
    assert not at.exception
    assert any("Fit score" == m.label for m in at.metric)


def test_headline_evidence_is_a_sentence_not_a_skill_list():
    r = match(RESUME, JD_DE, explain_with="none")
    quoted = r.explanation.split("the resume says “")[1].split("”")[0]
    assert len(quoted.split()) >= 6 and not quoted.startswith("Python, SQL")
