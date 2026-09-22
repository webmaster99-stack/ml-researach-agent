# Research Landscape Agent — Build Plan

> **For the coding agent:** This is the spec for a personal ML research tool. Build it milestone by milestone (see §9). At the end of each milestone, the project must run end-to-end and all tests must pass. Stop after each milestone and summarize what was built before continuing. Where this spec says "decide", pick the simplest option that works and note it in `DECISIONS.md`.

---

## 1. Goal

The user enters an ML topic (e.g. "RAG"). Instead of a long list of papers, the app produces a **research landscape** containing:

- **Themes:** the main sub-areas of the topic, each with a short explanation and its anchor papers.
- **Reading path:** an ordered "start here → then this" sequence, with a one-line reason for each step.
- **Paper cards:** problem, method, results and main contribution for every selected paper.
- **Relationships:** real citation links between the selected papers. These are used for the stretch-goal graph view.

The core problem this solves is **overwhelm and no clear starting point**. The synthesis step (§5.5) is the product; everything before it exists to feed it good material.

## 2. Confirmed requirements

| Area | Decision |
|---|---|
| Users | Single user (the author). Also a portfolio project to show employers. |
| UI | Streamlit web app, run locally. Later deployment target: Streamlit Community Cloud or Render. **Not Vercel** (it can't host Streamlit and has serverless time limits). |
| LLM provider | OpenAI only. |
| Budget | **$10 total OpenAI credit.** Prefer slower, better runs, but never at higher cost. |
| Data sources | arXiv, Semantic Scholar and OpenAlex. |
| Scale | 100–200 candidates narrowed to 20–40 selected papers. |
| Extraction input | Abstracts only (v1). |
| Time coverage | Both foundational classics and recent work, clearly labeled. |
| Broad topics | Map the whole topic; no narrowing dialog in v1. |
| Persistence | Yes: saved maps, and refreshing a topic later. |
| Test topics | RAG; LoRA / parameter-efficient fine-tuning; diffusion models. |
| User skills | Comfortable with Python, not with frontend work. Keep everything in Python. |

## 3. Tech stack

- Python 3.12, managed with **uv**.
- `httpx` for HTTP calls (with retries and backoff), `pydantic` v2 for schemas, the `openai` SDK.
- `SQLModel` over **SQLite**. The code must also work with Postgres through a `DATABASE_URL` environment variable.
- `numpy` and `scikit-learn` for clustering.
- `streamlit` for the UI.
- `pytest`, `ruff`, and GitHub Actions CI.
- **No agent framework** (no LangChain or LangGraph). The pipeline is a fixed sequence of plain, testable functions. This is a deliberate choice; record it in `DECISIONS.md`.

## 4. Architecture

```
topic
  │
  ▼
[1] expand      LLM: topic → 5–6 search queries
  ▼
[2] retrieve    arXiv + Semantic Scholar + OpenAlex
  │             → dedupe → enrich with citation data
  │             → snowball references
  ▼  ~150–200 candidates
[3] rank        embedding pre-filter (~60)
  │             → LLM re-rank → quota-based selection
  ▼  20–40 papers
[4] extract     LLM → structured JSON per paper
  ▼
[5] synthesize  clustering + LLM labels → themes
  │             + reading path + citation edges
  ▼
[6] persist     SQLite → Streamlit UI
```

### Principles

- **Each stage saves its output to the database.** Any stage can be re-run on its own without paying for the earlier ones. The command-line interface supports `--from-stage`.
- **Every external response is cached on disk**, keyed by request, for all HTTP and LLM calls. Re-running the same topic costs nothing.
- **Relationships come from real citation data, never from the LLM.**
- **All LLM output is validated against Pydantic schemas.** On validation failure, retry once, then fail loudly.

### Repository layout

```
research-landscape/
├── pyproject.toml
├── .env.example            # OPENAI_API_KEY, S2_API_KEY, OPENALEX_EMAIL, DATABASE_URL
├── README.md
├── DECISIONS.md
├── src/landscape/
│   ├── config.py           # settings (pydantic-settings), model names, quotas, cost cap
│   ├── llm.py              # OpenAI wrapper: structured output, token/cost tracking, budget cap
│   ├── embeddings.py
│   ├── cache.py            # disk cache for HTTP + LLM calls
│   ├── models.py           # Pydantic + SQLModel schemas (§6)
│   ├── db.py
│   ├── sources/
│   │   ├── arxiv.py
│   │   ├── semantic_scholar.py
│   │   └── openalex.py
│   ├── pipeline/
│   │   ├── expand.py
│   │   ├── retrieve.py
│   │   ├── rank.py
│   │   ├── extract.py
│   │   ├── synthesize.py
│   │   └── run.py          # orchestrator with progress callbacks
│   ├── prompts/            # one .md prompt template per LLM step
│   └── cli.py              # `landscape run "RAG"`, `landscape eval`
├── app/streamlit_app.py
├── eval/
│   ├── gold/{rag,peft,diffusion}.yaml
│   └── run_eval.py
└── tests/
    ├── fixtures/           # recorded API responses, so tests never hit the network or spend credits
    └── ...
```

## 5. Stage specifications

### 5.1 Query expansion (`expand.py`)

- One cheap LLM call. The input is the topic; the output is 5–6 queries covering:
  - synonyms and the full expansion of any acronym
  - major sub-areas
  - the known foundational terminology
- Always include the raw topic as one of the queries.

### 5.2 Retrieval and enrichment (`retrieve.py`, `sources/*`)

- **Search.** Run each query against:
  - the arXiv API (~30 results per query)
  - Semantic Scholar paper search
  - OpenAlex works search
- **Deduplicate** in this order: arXiv ID, then DOI, then normalized title (lowercase, no punctuation).
- **Enrich** each candidate with data from Semantic Scholar: citation count, influential citation count, year, venue, reference list and external IDs. Use OpenAlex to fill in missing fields.
- **Snowball citations:**
  - Take the top ~10 candidates by a preliminary score (embedding similarity × log citations).
  - Collect their references.
  - Add any reference cited by at least 3 of them, up to about 30 extra papers.

  This is how foundational papers get found even when their titles don't match the search keywords.
- Drop candidates that have no abstract.
- Cap the pool at **200 candidates**.
- **Rate limits:**
  - arXiv: at least 3 seconds between requests.
  - Semantic Scholar: send `S2_API_KEY` if one is set; otherwise throttle to about 1 request per second.
  - OpenAlex: send `mailto=OPENALEX_EMAIL`. **Check OpenAlex's current access requirements** before building this client, and record the outcome in `DECISIONS.md`.
- Use batch endpoints wherever they exist, such as Semantic Scholar's `/paper/batch`.

### 5.3 Ranking (`rank.py`)

1. **Embedding pre-filter.**
   - Embed the topic, its expanded queries, and each candidate's title + abstract.
   - Score each paper as its maximum cosine similarity to the topic or any query.
   - Keep the top ~60. Always keep papers that entered through snowballing if they rank in the top 60% of the pool.
2. **LLM re-rank.**
   - Send batches of 10 abstracts.
   - For each paper the model returns `relevance` (0–10), `role` (one of `foundational | core_method | survey | benchmark_eval | recent_advance | tangential`) and a short reason.
3. **Final score:**

   `0.55·relevance_norm + 0.30·influence_norm + 0.15·recency_norm`

   - `influence_norm` = log(1 + citations) divided by the paper's age in years (minimum 1), then normalized. The age adjustment stops new papers from being unfairly penalized.
   - Put the weights in `config.py`.
4. **Selection with quotas.** Target 30 papers (configurable range 20–40):
   - about 25% `foundational`
   - about 25% published in the last 18 months
   - 1–3 surveys
   - no papers with role `tangential`

   Fill any remaining slots by final score.

### 5.4 Extraction (`extract.py`)

- One LLM call per paper, with structured output (§6, `Extraction`).
- The prompt must say: **only use the abstract.** If results or numbers aren't stated, write `"Not stated in abstract"`. Never invent results or numbers.
- Cache each extraction by `paper_id` and reuse it across topics and runs.

### 5.5 Synthesis (`synthesize.py`)

- **Themes:**
  - Cluster the selected papers' embeddings (agglomerative clustering or k-means) into 3–7 clusters. Choose k by silhouette score, capped at 7.
  - One LLM call per cluster produces a theme name, a 2–3 sentence explanation, and 1–2 anchor papers.
  - The LLM labels the clusters; it doesn't invent the structure.
  - If a cluster clearly doesn't hold together, the LLM may flag a paper as misplaced. Reassign that paper to its next-closest cluster.
- **Reading path:**
  - One call, using a stronger model, over all the paper cards and themes.
  - The order is: 1 survey (if one exists) → foundational papers → one short track per theme → 2–3 recent advances.
  - Each step has a one-line "why read this now" and lists its prerequisites.
- **Overview:** a 1-paragraph summary of the whole field.
- **Edges:** citation links among the selected papers, taken from Semantic Scholar reference data.
- **Grounding check:**
  - Every paper ID in the LLM output must exist in the selected set.
  - If one doesn't, regenerate once; if it still fails, drop the invalid reference and log a warning.

### 5.6 Persistence and refresh

- Store runs, papers, extractions and landscapes (§6).
- **Refresh:**
  - Re-run retrieval for a saved topic.
  - Only rank and extract papers that are new.
  - Re-run synthesis.
  - Keep earlier versions of the landscape.

## 6. Data models (starting point)

```python
class Paper:            # SQLModel table
    paper_id: str           # canonical: "arxiv:XXXX" > "doi:..." > "s2:..."
    title: str
    abstract: str
    authors: list[str]
    year: int | None
    venue: str | None
    url: str
    citation_count: int | None
    influential_citation_count: int | None
    reference_ids: list[str]
    sources: list[str]      # which APIs returned it

class RankedPaper:
    paper_id: str
    relevance: float        # 0–10
    role: Literal["foundational","core_method","survey","benchmark_eval","recent_advance","tangential"]
    reason: str
    final_score: float

class Extraction:
    paper_id: str
    problem: str
    method: str
    results: str            # "Not stated in abstract" allowed
    contribution: str
    key_terms: list[str]
    prerequisites: list[str]  # concepts a reader should know first

class Theme:
    name: str
    description: str
    paper_ids: list[str]
    anchor_paper_ids: list[str]

class ReadingStep:
    order: int
    paper_id: str
    why_now: str
    track: str              # "Start here", "Foundations", theme name, "Recent"

class Landscape:        # SQLModel table
    id: int
    topic: str
    created_at: datetime
    version: int
    overview: str
    themes: list[Theme]
    reading_path: list[ReadingStep]
    edges: list[tuple[str, str]]   # (citing, cited)

class Run:              # SQLModel table
    id: int
    topic: str
    status: str
    stage: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    started_at: datetime
    finished_at: datetime | None
```

## 7. LLM usage and budget

- **Budget:** $10 of OpenAI credit in total, for development and use combined. Protect it.
- **Model choice:**
  - Before writing `config.py`, look up OpenAI's current pricing page.
  - Use the cheapest capable mini/nano-tier model for expansion, re-ranking and extraction.
  - Use a stronger model only for the reading-path call.
  - The cheapest current embedding model is fine.
  - Record the chosen models and their prices in `config.py` and `DECISIONS.md`.
- **Target cost:** under $0.10 per new topic run, and never more than $0.25.
- **Enforcement in `llm.py`:**
  - Log input and output tokens and the cost of every call.
  - Stop the run with a clear error if `MAX_COST_PER_RUN_USD` (default 0.25) would be exceeded.
  - Show the cost of each run in the UI and the command-line output.
  - Keep a running total of all spending in the database, and warn once it passes $7.
- **Tests never call OpenAI or any other live API.** Use recorded fixtures.
- During development, **use the disk cache aggressively**, and iterate on prompts against cached retrieval results.

## 8. Streamlit UI (`app/streamlit_app.py`)

- **Sidebar:**
  - saved landscapes (topic, date, version)
  - total spend so far
  - a "New topic" input
- **Run view:** a stage-by-stage progress display and a live cost counter. The pipeline runs in a background thread so the UI stays responsive.
- **Landscape view:**
  1. Overview paragraph.
  2. **Reading path:** a numbered list grouped by track, where each item expands to show its paper card.
  3. **Themes:** one expandable section per theme, containing its description and paper cards.
  4. **Paper card:** title (linked), year, citations, role badge (foundational or recent), and problem / method / results / contribution.
  5. Buttons for "Refresh topic" and "Export as Markdown".
- **Stretch goal (M7):** an interactive citation graph using `streamlit-agraph` or `pyvis`, with nodes colored by theme.

## 9. Milestones and acceptance criteria

| # | Milestone | Done when |
|---|---|---|
| M0 | **Setup** | Repo, uv project, `.env.example`, config, `llm.py` with cost tracking and budget cap, disk cache, CI running ruff + pytest. The gold lists in `eval/gold/` are written (§10). |
| M1 | **Thin end-to-end version** | `landscape run "RAG"` works with arXiv only, embedding ranking of the top 20, extraction, and simple clustering. It outputs a Markdown file with themes and paper cards and costs under $0.05. |
| M2 | **Retrieval** | Query expansion, Semantic Scholar + OpenAlex, deduplication, enrichment and snowballing all work. Unit tests pass with fixtures. The recall of candidates against the gold lists is reported. |
| M3 | **Ranking** | LLM re-rank, final score and quotas work. `landscape eval` reports gold-list recall of the *selected* papers for all 3 topics. Target: **at least 70% recall** on each. |
| M4 | **Synthesis** | Themes, reading path, overview and edges are produced, with grounding checks on. The Markdown export reads well by hand for all 3 topics. |
| M5 | **App and persistence** | The Streamlit UI (§8) works, with saved landscapes, topic refresh with versions, and cost display. |
| M6 | **Portfolio polish** | README (problem, architecture diagram, demo GIF or screenshots, cost per run, evaluation results table, design decisions), test coverage of the pipeline logic, and a clean CI run. |
| M7 | **Stretch** | Citation graph view; deployment to Streamlit Community Cloud with secrets configured. |

## 10. Evaluation

- `eval/gold/*.yaml` contains 8–10 must-include papers per topic, identified by title. The draft lists are below. At M0, look up each paper's ID through Semantic Scholar and store it, and flag any title that can't be matched.
  - **RAG:**
    - Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)
    - Dense Passage Retrieval for Open-Domain QA (Karpukhin et al., 2020)
    - REALM (Guu et al., 2020)
    - Leveraging Passage Retrieval with Generative Models / Fusion-in-Decoder (Izacard & Grave, 2020)
    - RETRO: Improving LMs by Retrieving from Trillions of Tokens (Borgeaud et al., 2021)
    - Atlas (Izacard et al., 2022)
    - ColBERT (Khattab & Zaharia, 2020)
    - HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels (Gao et al., 2022)
    - Self-RAG (Asai et al., 2023)
    - Retrieval-Augmented Generation for Large Language Models: A Survey (Gao et al., 2023)
  - **PEFT / LoRA:**
    - LoRA (Hu et al., 2021)
    - Parameter-Efficient Transfer Learning for NLP / Adapters (Houlsby et al., 2019)
    - Prefix-Tuning (Li & Liang, 2021)
    - The Power of Scale for Parameter-Efficient Prompt Tuning (Lester et al., 2021)
    - Intrinsic Dimensionality Explains the Effectiveness of LM Fine-Tuning (Aghajanyan et al., 2020)
    - QLoRA (Dettmers et al., 2023)
    - Few-Shot PEFT is Better and Cheaper than In-Context Learning / IA³ (Liu et al., 2022)
    - AdaLoRA (Zhang et al., 2023)
    - DoRA (Liu et al., 2024)
  - **Diffusion models:**
    - Deep Unsupervised Learning using Nonequilibrium Thermodynamics (Sohl-Dickstein et al., 2015)
    - Generative Modeling by Estimating Gradients of the Data Distribution (Song & Ermon, 2019)
    - DDPM (Ho et al., 2020)
    - DDIM (Song et al., 2020)
    - Score-Based Generative Modeling through SDEs (Song et al., 2020)
    - Improved DDPM (Nichol & Dhariwal, 2021)
    - Diffusion Models Beat GANs on Image Synthesis (Dhariwal & Nichol, 2021)
    - Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)
    - High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2021)
    - Scalable Diffusion Models with Transformers / DiT (Peebles & Xie, 2022)
- **Metrics reported by `landscape eval`:**
  - recall of the gold papers at the candidate stage and at the selected stage
  - cost per run
  - runtime
- **Grounding spot-check:**
  - For 10 random extractions per topic, a cheap LLM judge answers "is every claim supported by the abstract? yes/no".
  - Report the pass rate.
  - Only run it on demand (`--grounding`), to save budget.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Broad topics produce messy themes | Cap at 7 clusters; let the LLM flag misplaced papers. v2: drill into a single theme. |
| Abstracts undersell results | "Not stated in abstract" rule. v2: full text for the top ~10 papers. |
| API rate limits | Disk cache, batch endpoints, backoff, and a Semantic Scholar API key. |
| Budget overrun | Per-run cap, running total with a warning at $7, fixtures in tests, cache-first development. |
| Invented relationships | Edges only from citation data; grounding check on every paper ID. |

## 12. Out of scope for v1

Full-text PDF parsing, multi-user accounts, a narrowing dialog for broad topics, non-OpenAI providers, and deployment to Vercel.
