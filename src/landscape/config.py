"""Central settings, model choices, quotas and cost caps.

Model prices were looked up from https://developers.openai.com/api/docs/pricing
on 2026-09-21 (Standard tier, per 1M tokens) and are recorded here and in
DECISIONS.md. Re-check them before relying on cost estimates if much time
has passed.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_repo_root() -> Path:
    """The repo root (`src/landscape/config.py` -> two levels up), so `.env`,
    the disk cache and the SQLite file resolve to the same place regardless of
    the current working directory. Falls back to the cwd if this file isn't
    inside a checkout (e.g. installed into site-packages), where "two levels
    up" would be meaningless."""
    candidate = Path(__file__).resolve().parents[2]
    return candidate if (candidate / "pyproject.toml").exists() else Path.cwd()


REPO_ROOT = _find_repo_root()
_SQLITE_PREFIX = "sqlite:///"
# Hosted Postgres providers hand out `postgres://` or `postgresql://` URLs, which
# SQLAlchemy would send to psycopg2; the project depends on psycopg 3 instead.
_POSTGRES_DRIVER = "postgresql+psycopg://"
_POSTGRES_PREFIXES = ("postgres://", "postgresql://")


class ModelPrices(BaseModel):
    """USD per 1M tokens, Standard tier. Code constants, not environment-configurable."""

    # Cheapest current nano-tier chat model. Used for expand, rank and extract.
    cheap_model: str = "gpt-5-nano"
    cheap_input_per_1m: float = 0.05
    cheap_output_per_1m: float = 0.40

    # Stronger model, used only for the reading-path synthesis call.
    strong_model: str = "gpt-5-mini"
    strong_input_per_1m: float = 0.25
    strong_output_per_1m: float = 2.00

    # Cheapest current embedding model.
    embedding_model: str = "text-embedding-3-small"
    embedding_input_per_1m: float = 0.02


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    # --- credentials / connection ---
    openai_api_key: str = ""
    s2_api_key: str = ""
    openalex_api_key: str = ""
    # Relative sqlite paths are anchored to REPO_ROOT; validate_default so the
    # default (when DATABASE_URL isn't set) is anchored too, not just env values.
    database_url: str = Field("sqlite:///./landscape.db", validate_default=True)

    # Per-request limits for OpenAI calls. The SDK's defaults (10 min, 2 retries)
    # would let one hung call block a run for ~30 min. Nano calls take ~25 s;
    # 180 s leaves headroom for the strong-tier reading-path call. Overridable
    # via OPENAI_TIMEOUT_SECONDS / OPENAI_MAX_RETRIES.
    openai_timeout_seconds: float = 180.0
    openai_max_retries: int = 1

    # --- budget ---
    total_budget_usd: float = 10.00
    max_cost_per_run_usd: float = 0.25
    target_cost_per_run_usd: float = 0.10
    warn_total_spend_usd: float = 7.00

    # --- retrieval quotas (spec §5.2) ---
    arxiv_results_per_query: int = 30
    s2_results_per_query: int = 30
    openalex_results_per_query: int = 30
    s2_batch_chunk_size: int = 500  # S2's documented max ids per /paper/batch call
    s2_unauthenticated_batch_chunk_size: int = 100  # conservative; see DECISIONS.md
    snowball_top_n_candidates: int = 10
    snowball_min_shared_references: int = 3
    snowball_max_extra_papers: int = 30
    max_candidate_pool: int = 200

    # --- ranking quotas (spec §5.3) ---
    embedding_prefilter_top_n: int = 60
    snowball_keep_percentile: float = 0.60  # keep snowballed papers in top 60% of pool
    rerank_batch_size: int = 10
    selection_target: int = 30
    selection_min: int = 20
    selection_max: int = 40
    foundational_quota_pct: float = 0.25
    recent_quota_pct: float = 0.25
    recent_months: int = 18
    survey_quota_min: int = 1
    survey_quota_max: int = 3

    # final_score = relevance_weight * relevance_norm
    #             + influence_weight * influence_norm
    #             + recency_weight   * recency_norm
    relevance_weight: float = 0.55
    influence_weight: float = 0.30
    recency_weight: float = 0.15

    # --- synthesis (spec §5.5) ---
    min_theme_clusters: int = 3
    max_theme_clusters: int = 7

    # --- rate limits (spec §5.2) ---
    arxiv_min_seconds_between_requests: float = 3.0
    s2_unauthenticated_requests_per_second: float = 1.0
    s2_authenticated_min_seconds_between_requests: float = 1.1  # S2 keys: ~1 req/s
    openalex_min_seconds_between_requests: float = 0.1

    prices: ModelPrices = Field(default_factory=ModelPrices)

    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, url: str) -> str:
        """Resolve a *relative* sqlite file path against the repo root, so the
        DB doesn't move with the cwd. Applies to values from `.env` too (the
        `.env.example` default is `sqlite:///./landscape.db`), not just the
        code default. Absolute paths and `:memory:` are left untouched. A plain
        `postgres://` / `postgresql://` URL is pointed at the psycopg 3 driver;
        any other URL (e.g. one that already names a driver) is left alone."""
        for prefix in _POSTGRES_PREFIXES:
            if url.startswith(prefix):
                return _POSTGRES_DRIVER + url[len(prefix) :]
        if not url.startswith(_SQLITE_PREFIX):
            return url
        raw = url[len(_SQLITE_PREFIX) :]
        if not raw or raw.startswith(":memory:") or Path(raw).is_absolute():
            return url
        return _SQLITE_PREFIX + (REPO_ROOT / raw).resolve().as_posix()


settings = Settings()
