"""Turn raw resume / job-description text into retrievable units."""
from __future__ import annotations
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .skills import extract_skills

_BULLET = re.compile(r"^\s*(?:[-*•▪●◦‣]|\d+[.)])\s+(.*\S)\s*$")
_LEAD = re.compile(r"^\s*(?:[-*•▪●◦‣]|\d+[.)])\s+")
_REQ_HINT = re.compile(
    r"\b(experience|proficien\w*|knowledge|ability|familiar\w*|skilled|expertise|must|required|"
    r"years?|strong|hands-on|understanding)\b", re.I)
_SKIP_SECTION = re.compile(r"benefit|perk|about us|about the company|compensation|salary|what we offer|equal opportunity|how to apply", re.I)
_YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:\+\s*)?years?", re.I)

_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40, separators=["\n\n", "\n", ". ", " "])


def chunk_resume(text: str) -> list[str]:
    """One chunk per bullet/line (precise evidence); long paragraphs are split with a recursive splitter."""
    chunks: list[str] = []
    for line in text.splitlines():
        line = _LEAD.sub("", line).strip()
        if len(line) < 15:
            continue
        chunks.extend(_splitter.split_text(line) if len(line) > 300 else [line])
    return chunks


def _is_heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and not _BULLET.match(line) and len(s) < 60 and not s.endswith(".")


def extract_requirements(jd: str, max_n: int = 25) -> list[str]:
    reqs: list[str] = []
    skipping = False
    for line in jd.splitlines():
        if _is_heading(line):
            skipping = bool(_SKIP_SECTION.search(line))
            continue
        m = _BULLET.match(line)
        if m and not skipping:
            reqs.append(m.group(1).strip())
    if len(reqs) < 3:  # prose-style JD: fall back to requirement-like sentences
        for s in re.split(r"(?<=[.!?])\s+|\n+", jd):
            s = s.strip()
            if 20 <= len(s) <= 300 and (_REQ_HINT.search(s) or extract_skills(s)):
                reqs.append(s)
    seen, out = set(), []
    for r in reqs:
        k = r.lower()
        if len(r) >= 8 and k not in seen:
            seen.add(k)
            out.append(r)
    return out[:max_n]


def years_mentioned(text: str) -> int:
    """Largest 'N years' figure in the text (0 = unknown)."""
    vals = [int(x) for x in _YEARS.findall(text) if int(x) <= 40]
    return max(vals, default=0)
