"""Learned fit scorer: XGBoost over retrieval + skill features.

The shipped model is trained on SYNTHETIC resume/JD pairs (see README, "Limitations"). The pipeline
that produces the features is the real one; only the labels are simulated. Replace `make_dataset`
with real labelled pairs to get a production ranker.   Retrain:  python -m matcher.ranker
"""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier
from .skills import SKILLS, display_name
from .pipeline import FEATURES, analyze

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ranker.json"

FAMILIES = {
    "data_eng": ["python", "sql", "spark", "kafka", "airflow", "dbt", "databricks", "delta_lake", "snowflake", "redshift", "aws", "terraform", "docker", "etl", "data_quality", "streaming"],
    "ml_ai": ["python", "llm", "rag", "langchain", "embeddings", "faiss", "vector_search", "xgboost", "scikit_learn", "pytorch", "nlp", "machine_learning", "openai", "pandas"],
    "web": ["javascript", "typescript", "react", "rest_api", "git", "docker", "postgresql", "mongodb", "ci_cd", "java"],
    "design_bi": ["figma", "photoshop", "ux_design", "tableau", "power_bi", "sql"],
}
_JD_T = ["Strong experience with {s}", "Hands-on knowledge of {s}", "Proficiency in {s}", "Familiarity with {s} in production"]
_CV_T = ["Built production pipelines using {s}", "Led delivery of projects with {s}", "Designed and optimized systems on {s}", "Hands-on {s} development and tuning"]


def _skills_text(skills, templates, rng) -> str:
    return "\n".join("• " + rng.choice(templates).format(s=display_name(s)) for s in skills)


def make_dataset(n: int = 600, seed: int = 7):
    rng = random.Random(seed)
    X, y = [], []
    fams = list(FAMILIES)
    for _ in range(n):
        jf = rng.choice(fams)
        jd_sk = rng.sample(FAMILIES[jf], rng.randint(4, min(8, len(FAMILIES[jf]))))
        same = rng.random() < 0.6
        rf = jf if same else rng.choice([f for f in fams if f != jf])
        keep = rng.random() if same else rng.random() * 0.4
        cv_sk = [s for s in jd_sk if rng.random() < keep] + rng.sample(FAMILIES[rf], rng.randint(2, 6))
        cv_sk = list(dict.fromkeys(cv_sk))
        jd_text = "Requirements:\n" + _skills_text(jd_sk, _JD_T, rng)
        cv_text = f"Experience: {rng.randint(1, 9)}+ years in engineering.\n" + _skills_text(cv_sk, _CV_T, rng)
        if rng.random() < 0.5:
            jd_text = f"{rng.randint(1, 8)}+ years experience required.\n" + jd_text
        recall = len(set(jd_sk) & set(cv_sk)) / len(jd_sk)
        label = int(recall >= 0.6)
        if rng.random() < 0.06:
            label = 1 - label  # label noise
        try:
            f = analyze(cv_text, jd_text).features
        except ValueError:
            continue
        X.append([f[k] for k in FEATURES])
        y.append(label)
    return np.array(X, dtype="float32"), np.array(y)


def train(path: Path = MODEL_PATH, n: int = 600, seed: int = 7) -> XGBClassifier:
    X, y = make_dataset(n, seed)
    model = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.9, random_state=seed,
        monotone_constraints="(1,1,1,1,0,1,0)",  # more coverage / similarity / recall / experience never lowers the score
        eval_metric="logloss",
    )
    model.fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    return model


_model: XGBClassifier | None = None


def _load() -> XGBClassifier:
    global _model
    if _model is None:
        if MODEL_PATH.exists():
            _model = XGBClassifier()
            _model.load_model(MODEL_PATH)
        else:
            _model = train()
    return _model


def predict_score(features: dict[str, float]) -> float:
    x = np.array([[features[k] for k in FEATURES]], dtype="float32")
    return float(_load().predict_proba(x)[0, 1] * 100)


if __name__ == "__main__":
    from sklearn.model_selection import cross_val_score
    X, y = make_dataset()
    cv = cross_val_score(XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, monotone_constraints="(1,1,1,1,0,1,0)"), X, y, cv=5, scoring="roc_auc")
    print(f"synthetic 5-fold ROC-AUC: {cv.mean():.3f} ± {cv.std():.3f}  (n={len(y)}, positives={int(y.sum())})")
    train()
    print(f"saved {MODEL_PATH}")
