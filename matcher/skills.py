"""Skill taxonomy: canonical skill -> surface forms. Used for extraction and text normalization."""
from __future__ import annotations
import re
from functools import lru_cache

SKILLS: dict[str, list[str]] = {
    # languages
    "python": ["python"], "sql": ["sql", "t-sql"], "scala": ["scala"], "java": ["java"],
    "golang": ["golang", "Go"], "bash": ["bash", "shell scripting"],
    "javascript": ["javascript"], "typescript": ["typescript"],
    # data engineering
    "spark": ["apache spark", "pyspark", "spark"], "kafka": ["apache kafka", "kafka"],
    "flink": ["apache flink", "flink"], "airflow": ["apache airflow", "airflow", "astronomer"],
    "dbt": ["dbt"], "databricks": ["databricks"], "delta_lake": ["delta lake"],
    "hadoop": ["hadoop"], "hive": ["hive"], "etl": ["etl/elt", "etl", "elt"],
    "data_modeling": ["data modeling", "dimensional modeling", "dimensional models"],
    "data_quality": ["data quality", "data validation"], "streaming": ["streaming", "real-time", "real time"],
    # warehouses / databases
    "snowflake": ["snowflake"], "redshift": ["amazon redshift", "redshift"], "bigquery": ["bigquery"],
    "synapse": ["azure synapse", "synapse"], "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"], "mongodb": ["mongodb"],
    # cloud / devops
    "aws": ["aws", "amazon web services"], "azure": ["azure"], "gcp": ["gcp", "google cloud"],
    "glue": ["aws glue", "glue"], "kinesis": ["kinesis"], "terraform": ["terraform"],
    "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"],
    "ci_cd": ["ci/cd", "cicd", "continuous integration"], "git": ["github", "git"],
    "rest_api": ["rest apis", "rest api", "restful"],
    # ai / ml
    "llm": ["large language models", "large language model", "llms", "llm"],
    "rag": ["retrieval-augmented generation", "retrieval augmented generation", "rag"],
    "langchain": ["langchain"], "embeddings": ["embeddings", "embedding"], "faiss": ["faiss"],
    "vector_search": ["vector search", "vector database", "vector db"], "openai": ["openai"],
    "xgboost": ["xgboost"], "scikit_learn": ["scikit-learn", "sklearn"], "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"], "nlp": ["natural language processing", "nlp"],
    "machine_learning": ["machine learning"], "pandas": ["pandas"],
    # web / design / bi (also used to build contrasting examples)
    "react": ["react"], "tableau": ["tableau"], "power_bi": ["power bi", "powerbi"],
    "figma": ["figma"], "photoshop": ["photoshop"], "ux_design": ["ux design", "user research"],
}

_CASE_SENSITIVE = {"Go"}


def _pattern(alias: str) -> re.Pattern:
    flags = 0 if alias in _CASE_SENSITIVE else re.IGNORECASE
    body = re.escape(alias).replace(r"\ ", r"[\s\-]+")  # "data quality" also matches "data-quality"
    return re.compile(r"(?<![\w])" + body + r"(?![\w])", flags)


@lru_cache(maxsize=1)
def _compiled() -> list[tuple[str, re.Pattern]]:
    out = []
    for canon, aliases in SKILLS.items():
        # longest alias first so "apache spark" wins over "spark"
        for a in sorted(aliases, key=len, reverse=True):
            out.append((canon, _pattern(a)))
    return out


def extract_skills(text: str) -> set[str]:
    return {canon for canon, pat in _compiled() if pat.search(text)}


def canonicalize(text: str) -> str:
    """Replace every skill surface form with a single canonical token (pyspark -> skill_spark)."""
    for canon, aliases in SKILLS.items():
        for a in sorted(aliases, key=len, reverse=True):
            text = _pattern(a).sub(f" skill_{canon} ", text)
    return text


_PRETTY = {
    "sql": "SQL", "aws": "AWS", "gcp": "GCP", "etl": "ETL", "llm": "LLM", "rag": "RAG", "nlp": "NLP",
    "ci_cd": "CI/CD", "rest_api": "REST APIs", "dbt": "dbt", "faiss": "FAISS", "xgboost": "XGBoost",
    "openai": "OpenAI", "langchain": "LangChain", "postgresql": "PostgreSQL", "mysql": "MySQL",
    "mongodb": "MongoDB", "golang": "Go", "javascript": "JavaScript", "typescript": "TypeScript",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "bigquery": "BigQuery", "scikit_learn": "scikit-learn",
    "power_bi": "Power BI", "ux_design": "UX design", "spark": "Apache Spark", "kafka": "Apache Kafka",
    "airflow": "Apache Airflow", "flink": "Apache Flink", "kubernetes": "Kubernetes", "git": "Git",
}


def display_name(canon: str) -> str:
    return _PRETTY.get(canon) or canon.replace("_", " ").title()
