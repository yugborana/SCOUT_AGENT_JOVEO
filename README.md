# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown): how many jobs are open, what they pay, which skills employers want, and how hard the role will be to hire.

---

## What It Does
1. **Intakes & Normalizes** a hiring request (role, location, optional seniority, work mode, currency, and timeframe).
2. **Pauses for Clarification (`interrupt`)** if the request is ambiguous (e.g., `"Engineer, Texas"`), asking 1–3 targeted questions and resuming on the same `thread_id` with `Command(resume=...)`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip the pause.
3. **Plans & Approves Search (`interrupt`)** with 2–4 title variants, location, and date window (skippable via `--auto-approve`).
4. **Fetches & Deduplicates** real job postings via the Adzuna Jobs API exposed as a `@tool(response_format="content_and_artifact")` (with disk caching, 15s timeout, backoff, and bounded broadening up to 2 rounds if `< 30` postings).
5. **Enriches Truncated Snippets & Async Parallel Batching (`Send` API):** Recovers full descriptions from public ATS JSON APIs (Greenhouse, Lever, Ashby) when Adzuna snippets are truncated, fans out batches of 25 postings (`max_concurrency=2`) using native async LLM calls (`ainvoke_structured` + `_AsyncRateLimiter`) on a single event loop, and normalizes skills + semantic taxonomy categories in Python.
6. **Computes All Metrics in Python** (demand, recency, top employers, annualized salary bands, confidence tags, and hiring outlook) so the LLM never calculates or invents numbers.
7. **Generates & Validates Briefs** to JSON and Markdown, with a validation rewrite loop and deterministic template fallback.
8. **Durable Async Checkpoints & User Memory:** Persists pause/resume checkpoints across restarts via `AsyncSqliteSaver` (`scout_checkpoints.sqlite`) and long-term user preferences (`currency`, `work_mode`) via `AsyncSqliteStore` (`scout_memory.sqlite`), running end-to-end on a single async event loop.

---

## Graph Architecture

```mermaid
graph TD;
	__start__([__start__]):::first
	load_preferences(load_preferences)
	intake(intake)
	assess_request(assess_request)
	ask_user(ask_user)
	merge_answers(merge_answers)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_agent(fetch_agent)
	run_tools(run_tools)
	dedupe_filter(dedupe_filter)
	broaden_search(broaden_search)
	write_insufficient_brief(write_insufficient_brief)
	enrich_descriptions(enrich_descriptions)
	analyse_batch(analyse_batch)
	merge_analysis(merge_analysis)
	compute_metrics(compute_metrics)
	write_brief(write_brief)
	validate_brief(validate_brief)
	render(render)
	save_preferences(save_preferences)
	__end__([__end__]):::last
	__start__ --> load_preferences;
	load_preferences --> intake;
	intake -.-> assess_request;
	intake -.-> render;
	assess_request -.-> ask_user;
	assess_request -.-> plan_search;
	ask_user --> merge_answers;
	merge_answers --> assess_request;
	plan_search --> approve_plan;
	approve_plan --> fetch_agent;
	fetch_agent -.-> run_tools;
	fetch_agent -.-> dedupe_filter;
	run_tools --> fetch_agent;
	dedupe_filter -.-> broaden_search;
	dedupe_filter -.-> write_insufficient_brief;
	dedupe_filter -.-> enrich_descriptions;
	broaden_search --> fetch_agent;
	write_insufficient_brief --> render;
	enrich_descriptions -.-> analyse_batch;
	analyse_batch --> merge_analysis;
	merge_analysis --> compute_metrics;
	compute_metrics --> write_brief;
	write_brief --> validate_brief;
	validate_brief -.-> write_brief;
	validate_brief -.-> render;
	render --> save_preferences;
	save_preferences --> __end__;
```

---

## Setup

### 1. Prerequisites
- Python **3.11+**
- API keys:
  - **Adzuna** (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) — [developer.adzuna.com](https://developer.adzuna.com/)
  - **Groq** (`GROQ_API_KEY`) — [console.groq.com](https://console.groq.com/)
  - **Google Gemini** (`GOOGLE_API_KEY`) — [aistudio.google.com](https://aistudio.google.com/)
  - **Exa** (`EXA_API_KEY`, optional fallback behind `ENABLE_EXA=true`) — [dashboard.exa.ai](https://dashboard.exa.ai/)

### 2. Install
```bash
git clone https://github.com/yugborana/SCOUT_AGENT_JOVEO.git
cd SCOUT_AGENT_JOVEO
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Fill in your API keys in .env
```

---

## How to Run

### CLI
Set `PYTHONPATH=src` so the `scout` package resolves directly from `src/`:

```powershell
# Windows PowerShell
$env:PYTHONPATH = "src"
python -m scout "Data Analyst, Bangalore"
python -m scout "Engineer, Texas"
```

```bash
# macOS / Linux
PYTHONPATH=src python -m scout "Data Analyst, Bangalore"
PYTHONPATH=src python -m scout "Engineer, Texas"
```

Useful CLI flags:
- `--auto-approve` — skip the search-plan approval pause
- `--no-cache` — bypass the on-disk `.cache/` for Adzuna and batch analysis
- `--user-id <id>` — isolate/recall `AsyncSqliteStore` preferences (`currency`, `work_mode`)
- `--thread-id <id>` — resume a paused checkpointed run from `AsyncSqliteSaver`
- `--export-mermaid` — write the graph Mermaid diagram to `docs/graph.mmd`

Outputs are saved to `outputs/latest_brief.json` and `outputs/latest_brief.md`.

### Streamlit Web UI
```bash
streamlit run app/streamlit_app.py
```
The UI supports request submission, clarifying-question pauses, search-plan editing/approval, live per-node progress streaming, SQLite preference visibility, JSON/Markdown downloads, and a 5-run/session quota guard.

### Deploy to Streamlit Community Cloud
1. Push this repository (public) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/), click **New app**, select your repo and branch (`main`), and set **Main file path** to `app/streamlit_app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GROQ_API_KEY = "..."
   GOOGLE_API_KEY = "..."
   # Optional:
   # EXA_API_KEY = "..."
   # ENABLE_EXA = "false"
   ```
4. Deploy — `app/streamlit_app.py` automatically syncs `st.secrets` into environment variables.

---

## Confidence Tags & Hiring Outlook Thresholds
All thresholds live in [`src/scout/config.py`](src/scout/config.py):

### Confidence Tags
| Tag | Rule | Why |
|---|---|---|
| **High** | `>= 30` supporting postings **and** consistent evidence (salary `IQR / median <= 0.5`; top skill in `>= 40%` of postings) | Sample size is large enough for stable medians and proportions without single-posting skew. |
| **Medium** | `10–29` supporting postings, or `>= 30` with mixed spread/truncation | Directional market signal that should be shared with a caveat. |
| **Low** | `< 10` supporting postings | Thin sample; sensitive to outliers and incomplete disclosure. |

*Note:* When median description length is `<= 550` characters (truncated Adzuna snippets), skill confidence is capped at **Medium**.

### Salary Rules
- **Predicted salaries excluded:** Every record with `salary_is_predicted = 1` (string or int) is excluded and counted in `run_notes`.
- **Annualization:** Hourly rates within country bounds (e.g., US `7–300`) are multiplied by `2080`; monthly rates (India `8,000–99,999`) are multiplied by `12` and logged in `assumptions`. Values outside country annual bounds are dropped.
- **Minimum sample:** No salary band is published if fewer than `5` disclosed non-predicted postings exist.
- **INR formatting:** Displays both INR and Lakhs Per Annum (LPA). Optional cross-currency conversion uses the Frankfurter API.

### Hiring Outlook (Demand Proxy)
| Rating | Rule |
|---|---|
| **Hard to fill** | (`>= 30` analysed postings or `>= 100` total Adzuna matches) AND `>= 15` distinct employers AND `>= 40%` of postings older than 21 days; OR niche (`< 10` postings) with `>= 40%` stale ads |
| **Competitive** | High volume + `>= 15` employers (mostly fresh), or moderate competition (`>= 15` postings and `>= 5` employers) |
| **Favourable** | Lower volume and fewer competing employers with mostly fresh postings |

---

## Sample Runs & Write-Up
- [`samples/clear_data_analyst_bangalore/`](samples/clear_data_analyst_bangalore/) — clear request (`0` clarifying questions)
- [`samples/ambiguous_engineer_texas/`](samples/ambiguous_engineer_texas/) — ambiguous request (paused for clarification, resumed, and completed)
- [`WRITEUP.md`](WRITEUP.md) — one-page architecture, HITL, failure modes, and roadmap notes

---

## Known Limitations
- **Truncated snippets:** Adzuna returns ~500-character description snippets rather than full job descriptions, so skill counts understate true JD requirements (public ATS enrichment recovers full JDs only when an employer uses Greenhouse, Lever, or Ashby).
- **Low salary disclosure:** Many postings omit pay (especially in India), and predicted salaries are excluded, reducing compensation sample sizes.
- **Limited country coverage:** Only supported Adzuna countries (`in`, `us`, `gb`, `ca`, `au`, `de`, `sg`) are queried.
- **Metro-radius matching:** Adzuna's `where` parameter searches a geographic radius around cities (e.g., `"Seattle"` includes nearby Bellevue/Redmond).
- **Demand ≠ supply:** Adzuna reflects active job postings, not candidate availability.
- **Imperfect deduplication & extraction:** Cross-publisher reposts with reworded titles can slip past fuzzy matching, and small extraction models can miss niche skills.

*Powered by **Jobs by Adzuna**.*
