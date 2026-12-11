"""Orchestration: parse -> embed -> retrieve evidence per requirement -> features -> learned score -> explanation."""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
import numpy as np
from .parsing import chunk_resume, extract_requirements, years_mentioned
from .skills import extract_skills
from .embeddings import get_embedder
from .retrieval import ResumeIndex

FEATURES = ["coverage", "mean_top_sim", "mean_best_sim", "skill_recall", "skill_precision", "years_gap", "n_reqs"]


@dataclass
class RequirementMatch:
    requirement: str
    evidence: str
    similarity: float
    required_skills: list[str]
    missing_skills: list[str]
    covered: bool


@dataclass
class Analysis:
    matches: list[RequirementMatch]
    jd_skills: set[str]
    resume_skills: set[str]
    features: dict[str, float]

    @property
    def missing_skills(self) -> list[str]:
        """Skills the JD needs that the resume lacks. 'X or Y' requirements only count if neither is present."""
        return sorted({s for m in self.matches for s in m.missing_skills})

    @property
    def matched_skills(self) -> list[str]:
        return sorted(self.jd_skills & self.resume_skills)


@dataclass
class MatchResult:
    score: float
    analysis: Analysis
    explanation: str
    embedder: str
    ranker: str = "xgboost"

    def to_dict(self) -> dict:
        a = self.analysis
        return {
            "score": round(self.score, 1), "embedder": self.embedder, "explanation": self.explanation,
            "matched_skills": a.matched_skills, "missing_skills": a.missing_skills,
            "features": {k: round(v, 3) for k, v in a.features.items()},
            "requirements": [asdict(m) for m in a.matches],
        }


_OR = re.compile(r"\bor\b", re.I)


def _rerank(hits, req_skills: set[str]):
    """Prefer evidence sentences that contain the required skills; demote bare skill-list lines."""
    def key(h):
        have = extract_skills(h.chunk)
        overlap = len(req_skills & have) / len(req_skills) if req_skills else 0.0
        return h.score + 0.25 * overlap - (0.12 if len(have) >= 6 else 0.0)
    return sorted(hits, key=key, reverse=True)


def analyze(resume: str, jd: str, embedder="tfidf", top_k: int = 3) -> Analysis:
    emb = get_embedder(embedder) if isinstance(embedder, str) else embedder
    chunks, reqs = chunk_resume(resume), extract_requirements(jd)
    if not chunks:
        raise ValueError("Could not find any content in the resume.")
    if not reqs:
        raise ValueError("Could not find any requirements in the job description.")
    emb.fit(chunks + reqs)
    hits = ResumeIndex(chunks, emb).search(reqs, k=max(top_k, 5))

    resume_skills, jd_skills = extract_skills(resume), extract_skills(jd)
    matches: list[RequirementMatch] = []
    for req, hs in zip(reqs, hits):
        req_skills = extract_skills(req)
        any_of = bool(_OR.search(req)) and bool(req_skills & resume_skills)  # "LLM or RAG": one is enough
        missing = [] if any_of else sorted(req_skills - resume_skills)
        hs = _rerank(hs, req_skills)
        best = hs[0] if hs else None
        sim = best.score if best else 0.0
        covered = any_of or (not missing and bool(req_skills)) or (sim >= emb.covered_threshold and len(missing) < max(1, len(req_skills)))
        matches.append(RequirementMatch(req, best.chunk if best else "", sim, sorted(req_skills), missing, covered))

    sims = np.array([m.similarity for m in matches])
    top_means = np.array([np.mean([h.score for h in hs]) if hs else 0.0 for hs in hits])
    ry, jy = years_mentioned(resume), years_mentioned(jd)
    feats = {
        "coverage": float(np.mean([m.covered for m in matches])),
        "mean_top_sim": float(top_means.mean()),
        "mean_best_sim": float(sims.mean()),
        "skill_recall": len(jd_skills & resume_skills) / len(jd_skills) if jd_skills else 0.0,
        "skill_precision": len(jd_skills & resume_skills) / len(resume_skills) if resume_skills else 0.0,
        "years_gap": float(np.clip(ry - jy, -5, 5)) if ry and jy else 0.0,
        "n_reqs": float(len(matches)),
    }
    return Analysis(matches, jd_skills, resume_skills, feats)


def match(resume: str, jd: str, embedder: str = "tfidf", explain_with: str = "auto", client=None) -> MatchResult:
    from .ranker import predict_score
    from .explain import explain
    a = analyze(resume, jd, embedder)
    score = predict_score(a.features)
    return MatchResult(score, a, explain(a, score, explain_with, client), embedder)
