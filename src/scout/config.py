"""Centralized configuration for models, limits, thresholds, and paths.

All model IDs, API timeouts, rate limits, and business thresholds live here
so they are easy to inspect, tune, and explain without hunting across modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# LLM Models & Temperatures
# ---------------------------------------------------------------------------
REASONING_MODEL = "openai/gpt-oss-120b"  # Groq
EXTRACTION_MODEL = "gemini-3.5-flash-lite"  # Google Gemini Flash-Lite

ASSESSMENT_TEMPERATURE = 0.0
EXTRACTION_TEMPERATURE = 0.0
BRIEF_TEMPERATURE = 0.2

# ---------------------------------------------------------------------------
# HTTP & Rate Limits (Free-tier budgets)
# ---------------------------------------------------------------------------
HTTP_TIMEOUT_SECONDS = 15.0
MAX_HTTP_RETRIES = 3

GROQ_RPM = 10
GROQ_RPD = 100
GROQ_TPM = 8_000

ADZUNA_RPM = 25
ADZUNA_RPD = 250
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

# ---------------------------------------------------------------------------
# Graph & Search Limits
# ---------------------------------------------------------------------------
MAX_CLARIFY_ROUNDS = 2
MAX_BROADEN_ROUNDS = 2
MAX_TOOL_CALLS_PER_ATTEMPT = 6

MIN_RELEVANT_POSTINGS = 30
DEFAULT_MAX_DAYS_OLD = 30
BROADEN_MAX_DAYS_OLD = 60
DEFAULT_TARGET_POSTINGS = 100
MAX_TARGET_POSTINGS = 300
ADZUNA_RESULTS_PER_PAGE = 50
FUZZY_DEDUPE_THRESHOLD = 90

# ---------------------------------------------------------------------------
# Batching & Fan-out
# ---------------------------------------------------------------------------
BATCH_SIZE = 25
MAX_CONCURRENCY = 2

# ---------------------------------------------------------------------------
# Salary & Confidence Thresholds
# ---------------------------------------------------------------------------
MIN_DISCLOSED_SALARIES = 5
HOURS_PER_YEAR = 2080
MONTHS_PER_YEAR = 12

CONFIDENCE_HIGH_MIN_POSTINGS = 30
CONFIDENCE_MEDIUM_MIN_POSTINGS = 10
CONFIDENCE_SALARY_IQR_MEDIAN_MAX = 0.5
CONFIDENCE_SKILL_MIN_SHARE = 0.40

# Per-country annual salary plausibility bounds (local currency)
ANNUAL_SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "in": (120_000.0, 20_000_000.0),
    "us": (20_000.0, 1_000_000.0),
    "gb": (15_000.0, 600_000.0),
    "ca": (25_000.0, 800_000.0),
    "au": (30_000.0, 800_000.0),
    "de": (20_000.0, 500_000.0),
    "sg": (24_000.0, 800_000.0),
}

COUNTRY_CURRENCIES: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "sg": "SGD",
}

HOURLY_SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "us": (7.0, 300.0),
    "gb": (8.0, 250.0),
    "ca": (10.0, 300.0),
    "au": (15.0, 350.0),
    "de": (10.0, 250.0),
    "sg": (8.0, 250.0),
}

MONTHLY_SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "in": (8_000.0, 99_999.0),
}

SNIPPET_TRUNCATION_CHARS = 550
MAX_ATS_ENRICH = 15
ATS_TITLE_MATCH_THRESHOLD = 80
ATS_TIMEOUT_SECONDS = 6.0

# Hiring outlook thresholds (Adzuna demand proxy)
OUTLOOK_HIGH_VOLUME_POSTINGS = 30
OUTLOOK_HIGH_TOTAL_MATCHES = 100
OUTLOOK_HIGH_EMPLOYERS = 15
OUTLOOK_STALE_DAYS = 21
OUTLOOK_STALE_SHARE = 0.40
OUTLOOK_NICHE_MAX_POSTINGS = 10
