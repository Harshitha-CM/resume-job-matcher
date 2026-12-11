"""Usage: python -m matcher.cli RESUME JOB_DESCRIPTION [--embedder tfidf|openai|sbert] [--explain auto|none|anthropic|openai] [--json]"""
from __future__ import annotations
import argparse
import json
from .loaders import read_document
from .pipeline import match
from .skills import display_name


def main() -> None:
    ap = argparse.ArgumentParser(description="Match a resume against a job description.")
    ap.add_argument("resume"); ap.add_argument("job")
    ap.add_argument("--embedder", default="tfidf"); ap.add_argument("--explain", default="none")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = match(read_document(a.resume), read_document(a.job), a.embedder, a.explain)
    if a.json:
        print(json.dumps(r.to_dict(), indent=2)); return
    print(f"\nFit score: {r.score:.0f}/100   (embedder={r.embedder})\n")
    for m in r.analysis.matches:
        print(f"{'✓' if m.covered else '✗'} {m.requirement}\n    ↳ {m.evidence or '—'}  (sim {m.similarity:.2f})")
    print("\nMissing skills:", ", ".join(display_name(s) for s in r.analysis.missing_skills) or "none")
    print("\n" + r.explanation)


if __name__ == "__main__":
    main()
