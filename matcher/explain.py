"""Grounded explanations. An LLM (Claude or OpenAI) may only use the retrieved evidence; falls back to a template."""
from __future__ import annotations
import json
import os
from .skills import display_name, extract_skills

SYSTEM = (
    "You are a precise recruiting analyst. Explain a resume-to-job match in 3-5 sentences using ONLY the "
    "evidence provided. Never invent employers, skills, metrics or experience. Name the strongest matched "
    "requirements with their evidence, then the real gaps, then one concrete suggestion. Plain text."
)


def _payload(a, score: float) -> str:
    return json.dumps({
        "fit_score": round(score, 1),
        "matched_skills": [display_name(s) for s in a.matched_skills],
        "missing_skills": [display_name(s) for s in a.missing_skills],
        "requirements": [
            {"requirement": m.requirement, "best_resume_evidence": m.evidence, "covered": m.covered}
            for m in a.matches[:12]
        ],
    }, indent=1)


def template_explanation(a, score: float) -> str:
    covered = [m for m in a.matches if m.covered]
    gaps = [m for m in a.matches if not m.covered]
    verdict = "strong" if score >= 75 else "moderate" if score >= 50 else "weak"
    parts = [f"Overall this is a {verdict} match ({score:.0f}/100): {len(covered)} of {len(a.matches)} requirements are backed by resume evidence."]
    if covered:
        # prefer real achievement sentences over bare skill lists as the headline evidence
        prose = [m for m in covered if len(extract_skills(m.evidence)) < 6 and len(m.evidence.split()) >= 6]
        top = max(prose or covered, key=lambda m: m.similarity + (0.2 if m.required_skills and not m.missing_skills else 0))
        parts.append(f"Strongest evidence: for “{top.requirement}” the resume says “{top.evidence.rstrip('.')}”.")
    if a.missing_skills:
        parts.append("Skills asked for but not found in the resume: " + ", ".join(display_name(s) for s in a.missing_skills) + ".")
    elif gaps:
        parts.append(f"Least-supported requirement: “{gaps[0].requirement}”.")
    return " ".join(parts)


def _llm(a, score, provider, client):
    user = "Match data:\n" + _payload(a, score)
    if provider == "anthropic":
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        r = client.messages.create(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"), max_tokens=500, system=SYSTEM,
                                   messages=[{"role": "user", "content": user}])
        return r.content[0].text.strip()
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    r = client.chat.completions.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), max_tokens=500,
                                       messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    return r.choices[0].message.content.strip()


def explain(a, score: float, provider: str = "auto", client=None) -> str:
    if provider == "auto":
        provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai" if os.getenv("OPENAI_API_KEY") else "none"
    if provider == "none":
        return template_explanation(a, score)
    try:
        return _llm(a, score, provider, client)
    except Exception as e:  # never fail the match because the explanation failed
        return template_explanation(a, score) + f"  (LLM explanation unavailable: {type(e).__name__})"
