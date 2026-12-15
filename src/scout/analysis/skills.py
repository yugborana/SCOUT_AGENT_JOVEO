"""Skill normalization with alias map, noise stripping, safe fuzzy merge, and taxonomy."""

from __future__ import annotations

import re

from rapidfuzz import fuzz

# Explicit canonical mapping for common variants.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "ms powerbi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "mysql": "MySQL",
    "plsql": "PL/SQL",
    "pl/sql": "PL/SQL",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud",
    "aws": "AWS",
    "aws cloud": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tableau": "Tableau",
    "looker": "Looker",
    "domo": "Domo",
    "qlik": "Qlik",
    "qlikview": "Qlik",
    "qlik sense": "Qlik",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "databricks": "Databricks",
    "dbt": "dbt",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "etl": "ETL",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "git": "Git",
    "github": "Git",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "rest": "REST API",
    "rest api": "REST API",
    "restful api": "REST API",
    "restful apis": "REST API",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "nlp": "NLP",
    "llm": "LLM",
    "llms": "LLM",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "linux": "Linux",
}

# Semantic taxonomy grouping normalized skills into higher-level families.
SKILL_TAXONOMY: dict[str, str] = {
    "SQL": "Databases & SQL",
    "PostgreSQL": "Databases & SQL",
    "MySQL": "Databases & SQL",
    "SQL Server": "Databases & SQL",
    "PL/SQL": "Databases & SQL",
    "T-SQL": "Databases & SQL",
    "Oracle": "Databases & SQL",
    "MongoDB": "Databases & SQL",
    "Redis": "Databases & SQL",
    "NoSQL": "Databases & SQL",
    "Snowflake": "Databases & SQL",
    "BigQuery": "Databases & SQL",
    "Redshift": "Databases & SQL",
    "Python": "Programming Languages",
    "R": "Programming Languages",
    "Java": "Programming Languages",
    "JavaScript": "Programming Languages",
    "TypeScript": "Programming Languages",
    "C": "Programming Languages",
    "C++": "Programming Languages",
    "C#": "Programming Languages",
    "C/C++": "Programming Languages",
    "Go": "Programming Languages",
    "Rust": "Programming Languages",
    "Scala": "Programming Languages",
    "SAS": "Programming Languages",
    "Power BI": "BI & Visualization",
    "Power Query": "BI & Visualization",
    "DAX": "BI & Visualization",
    "Tableau": "BI & Visualization",
    "Looker": "BI & Visualization",
    "Excel": "BI & Visualization",
    "Domo": "BI & Visualization",
    "Qlik": "BI & Visualization",
    "Business Intelligence": "BI & Visualization",
    "AWS": "Data Engineering & Cloud",
    "Azure": "Data Engineering & Cloud",
    "Google Cloud": "Data Engineering & Cloud",
    "Apache Spark": "Data Engineering & Cloud",
    "PySpark": "Data Engineering & Cloud",
    "Databricks": "Data Engineering & Cloud",
    "Apache Airflow": "Data Engineering & Cloud",
    "ETL": "Data Engineering & Cloud",
    "dbt": "Data Engineering & Cloud",
    "Kafka": "Data Engineering & Cloud",
    "Hadoop": "Data Engineering & Cloud",
    "Scikit-learn": "ML & Statistics",
    "PyTorch": "ML & Statistics",
    "TensorFlow": "ML & Statistics",
    "Pandas": "ML & Statistics",
    "NumPy": "ML & Statistics",
    "Machine Learning": "ML & Statistics",
    "Statistics": "ML & Statistics",
    "NLP": "ML & Statistics",
    "LLM": "ML & Statistics",
    "Docker": "DevOps & Systems",
    "Kubernetes": "DevOps & Systems",
    "Linux": "DevOps & Systems",
    "Git": "DevOps & Systems",
    "CI/CD": "DevOps & Systems",
    "Terraform": "DevOps & Systems",
    "React": "Web & APIs",
    "Node.js": "Web & APIs",
    "FastAPI": "Web & APIs",
    "Django": "Web & APIs",
    "Flask": "Web & APIs",
    "Spring Boot": "Web & APIs",
    "REST API": "Web & APIs",
    "GraphQL": "Web & APIs",
}

# Short or distinct language names that must NEVER be fuzzy-merged with each other.
_PROTECTED_SKILLS: set[str] = {
    "c",
    "c++",
    "c#",
    "r",
    "go",
    "java",
    "javascript",
    "typescript",
    "rust",
    "scala",
    "sql",
    "nosql",
    "sas",
    "aws",
    "gcp",
    "etl",
    "bi",
    "git",
}


def normalize_skill(raw: str) -> str:
    """Normalize a skill string via cleanup, version stripping, and alias mapping."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    if not cleaned:
        return ""

    # Strip trailing version numbers (e.g. "Python 3" -> "Python") except C/C++/C#.
    if cleaned.lower() not in _PROTECTED_SKILLS:
        cleaned = re.sub(r"\s+v?\d+(?:\.\d+)?$", "", cleaned, flags=re.IGNORECASE).strip()

    # Strip trailing "programming" / "language" / "framework" qualifiers.
    cleaned = re.sub(
        r"\s+(?:programming|language|framework|library|tool)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def categorize_skill(canonical_skill: str) -> str:
    """Map a normalized skill into a semantic skill category."""
    if canonical_skill in SKILL_TAXONOMY:
        return SKILL_TAXONOMY[canonical_skill]

    low = canonical_skill.lower()
    for known, cat in SKILL_TAXONOMY.items():
        if known.lower() == low:
            return cat

    if any(tok in low for tok in ("sql", "database", "postgres", "mongo", "warehouse")):
        return "Databases & SQL"
    if any(tok in low for tok in ("cloud", "aws", "azure", "spark", "kafka", "pipeline", "etl")):
        return "Data Engineering & Cloud"
    if any(tok in low for tok in ("bi", "dashboard", "visual", "excel", "report")):
        return "BI & Visualization"
    if any(tok in low for tok in ("ml", "ai", "stat", "regression", "model", "learning")):
        return "ML & Statistics"
    if any(tok in low for tok in ("docker", "kuber", "linux", "ci/cd", "devops")):
        return "DevOps & Systems"
    if any(tok in low for tok in ("api", "web", "frontend", "backend", "react", "node")):
        return "Web & APIs"
    return "Other"


def merge_similar_skills(skill_counts: dict[str, int], threshold: int = 92) -> dict[str, int]:
    """Merge near-duplicate skill labels safely without conflating distinct languages."""
    ordered = sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    canonical: dict[str, int] = {}

    for skill, count in ordered:
        skill_lower = skill.lower()
        if skill_lower in _PROTECTED_SKILLS or len(skill_lower) < 5:
            canonical[skill] = canonical.get(skill, 0) + count
            continue

        matched_target: str | None = None
        for existing in canonical:
            existing_lower = existing.lower()
            if existing_lower in _PROTECTED_SKILLS or len(existing_lower) < 5:
                continue
            if fuzz.ratio(skill_lower, existing_lower) >= threshold:
                matched_target = existing
                break

        if matched_target is not None:
            canonical[matched_target] += count
        else:
            canonical[skill] = count

    return canonical
