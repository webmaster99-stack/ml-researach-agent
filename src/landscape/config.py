"""Central settings, model choices, quotas and cost caps.

Model prices were looked up from https://developers.openai.com/api/docs/pricing
on 2026-09-21 (Standard tier, per 1M tokens) and are recorded here and in
DECISIONS.md. Re-check them before relying on cost estimates if much time
has passed.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- credentials / connection ---
    openai_api_key: str = ""
    s2_api_key: str = ""
    openalex_api_key: str = ""
    database_url: str = "sqlite:///./landscape.db"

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
    s2_authenticated_min_seconds_between_requests: float = 0.15
    openalex_min_seconds_between_requests: float = 0.1

    prices: ModelPrices = Field(default_factory=ModelPrices)


settings = Settings()
