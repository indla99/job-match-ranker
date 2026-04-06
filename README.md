# Job Match Ranker

An agentic AI system that analyzes how well a resume matches a job description using a multi-tool autonomous agent architecture. The system uses deterministic scoring tools (ATS keyword matching, experience calculation, skill inference) combined with an LLM agent loop for nuanced analysis.

## Architecture

The core design decision was to separate **deterministic scoring** from **LLM judgment**:

```
Input (Resume + JD)
    |
    v
[Pre-computation Layer] ── runs locally, no API calls
    ├── ATS Keyword Scanner (150+ skill taxonomy, 400+ variants)
    ├── Experience Calculator (date parsing, years-per-skill math)
    ├── Related Skill Inference (knowledge graph of 50+ tech clusters)
    └── Web Scraper (company research)
    |
    v
[Agent Loop] ── LLM with tool-use, constrained by pre-computed data
    ├── Scores each requirement (informed by ATS/experience data)
    ├── Self-critiques via math-based score calculator
    └── Generates rewrites and summary
    |
    v
[Score Enforcement] ── mathematical formula, not LLM opinion
    ├── Must-haves = 75% weight, nice-to-haves = 25%
    ├── met = full credit, partial = 35%, missing = 0
    └── Hard caps: 1 missing must-have = max 70, 2 = max 52, 3 = max 38
```

The LLM agent can only operate within bounds set by the deterministic tools. It cannot inflate scores because the critique tool enforces the mathematical formula.

### Why this design?

Most resume matchers use a single LLM prompt and trust whatever score it returns. This is unreliable — LLMs are systematically generous. My approach:

1. **Pre-compute facts locally** — years of experience, keyword presence, skill adjacency
2. **Feed facts to the agent** — so it scores based on data, not vibes
3. **Enforce score mathematically** — the agent must use the calculated score (+/- 5 points)
4. **Validate with 69 automated tests** — including a 31-test scoring accuracy suite

## Features

- **Single Analysis** — Upload resume + paste JD (or URL), get detailed match breakdown
- **Compare Multiple JDs** — Upload resume once, add multiple jobs, see ranked comparison
- **Job URL Scraping** — Paste LinkedIn, Greenhouse, Lever, Indeed URLs directly
- **ATS Keyword Scanner** — 150+ canonical skills with 400+ variant spellings
- **Experience Calculator** — Parses dates from resume, calculates actual years per skill
- **Related Skill Inference** — Knowledge graph: knows Kubernetes implies Docker exposure
- **Streaming Progress** — SSE-based real-time progress updates via the UI
- **Math-Based Scoring** — Deterministic formula with hard caps, not LLM opinion
- **Privacy-First** — No raw resume text stored, evidence truncated, 24h auto-expiry
- **Optional API Auth** — API key middleware for hosted deployments

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn
- **LLM**: Anthropic SDK (tool-use agent loop)
- **PDF Parsing**: PyMuPDF
- **Storage**: SQLite (auto-expiring)
- **Scraping**: httpx (site-specific scrapers for LinkedIn, Greenhouse, Lever, Indeed)
- **Testing**: pytest (69 tests)
- **Deployment**: Docker, Railway, Fly.io

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your ANTHROPIC_API_KEY

uvicorn app.main:app --reload
```

Open `http://localhost:8000`

### Docker

```bash
cp .env.example .env
docker compose up --build
```

### Deploy to Railway

```bash
npx @railway/cli login
npx @railway/cli init
npx @railway/cli up
# Set ANTHROPIC_API_KEY in dashboard
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/analyze/stream` | SSE streaming analysis |
| `POST` | `/analyze` | Synchronous analysis |
| `POST` | `/compare/stream` | Compare multiple JDs (streaming) |
| `POST` | `/compare` | Compare multiple JDs |
| `GET` | `/analyses` | List past analyses |
| `GET` | `/analyses/{id}` | Get specific analysis |
| `DELETE` | `/analyses/{id}` | Delete analysis |
| `GET` | `/comparisons` | List past comparisons |
| `GET` | `/comparisons/{id}` | Get specific comparison |

## Testing

```bash
pytest tests/ -v                          # all 69 tests
pytest tests/test_scoring_accuracy.py -v  # 31 scoring validation tests
```

The scoring accuracy suite validates:
- Experience calculator against known date ranges
- ATS keyword matching precision
- Related skill inference correctness
- Score formula caps and penalties
- End-to-end scenarios (strong match, weak match, partial match)

## Project Structure

```
app/
├── main.py        # FastAPI endpoints, auth middleware, SSE streaming
├── analyzer.py    # Agent loop with pre-computation optimization
├── tools.py       # Deterministic scoring tools + skill taxonomy
├── scraper.py     # Site-specific job URL scrapers
├── models.py      # Pydantic schemas
├── database.py    # SQLite with PII stripping + auto-expiry
├── config.py      # Environment configuration
└── prompts.py     # LLM prompt templates
tests/
├── test_api.py              # API endpoint tests
├── test_analyzer.py         # Agent loop + tool tests
├── test_parser.py           # PDF extraction tests
└── test_scoring_accuracy.py # Scoring validation suite
```
