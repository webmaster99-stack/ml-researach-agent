"""Thin OpenAI wrapper: structured output, token/cost tracking, and a hard
per-run budget cap.

Every call is cached on disk first (see `cache.py`) — a cache hit costs
nothing and isn't counted against the budget. Cross-run cumulative spend
(the $7 warning, §7) is tracked in the database once `db.py` exists (M1+);
`CostTracker` here only covers a single run/process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from landscape.cache import DiskCache, make_key
from landscape.config import settings

ModelT = TypeVar("ModelT", bound=BaseModel)

Tier = Literal["cheap", "strong"]


class BudgetExceededError(RuntimeError):
    """Raised when a call would push this run's spend over max_cost_per_run_usd."""


class StructuredOutputError(RuntimeError):
    """Raised when the model fails to return a schema-valid response twice."""


@dataclass
class CostTracker:
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    calls: list[dict] = field(default_factory=list)

    def add(self, *, model: str, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.cost_usd += cost_usd
        self.calls.append(
            {
                "model": model,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
            }
        )


def _tier_model_and_prices(tier: Tier) -> tuple[str, float, float]:
    prices = settings.prices
    if tier == "cheap":
        return prices.cheap_model, prices.cheap_input_per_1m, prices.cheap_output_per_1m
    return prices.strong_model, prices.strong_input_per_1m, prices.strong_output_per_1m


def estimate_cost(tier: Tier, tokens_in: int, tokens_out: int) -> float:
    _model, price_in, price_out = _tier_model_and_prices(tier)
    return (tokens_in / 1_000_000) * price_in + (tokens_out / 1_000_000) * price_out


class LLMClient:
    def __init__(
        self,
        client: OpenAI | None = None,
        cache: DiskCache | None = None,
        tracker: CostTracker | None = None,
        max_cost_per_run_usd: float = settings.max_cost_per_run_usd,
    ) -> None:
        self._client = client
        self.cache = cache or DiskCache()
        self.tracker = tracker or CostTracker()
        self.max_cost_per_run_usd = max_cost_per_run_usd

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=settings.openai_api_key,
                timeout=settings.openai_timeout_seconds,
                max_retries=settings.openai_max_retries,
            )
        return self._client

    def _check_budget(self) -> None:
        if self.tracker.cost_usd >= self.max_cost_per_run_usd:
            raise BudgetExceededError(
                f"Run has spent ${self.tracker.cost_usd:.4f}, at or over the "
                f"${self.max_cost_per_run_usd:.2f} per-run cap. Stopping before "
                "making another paid call."
            )

    def complete_structured(
        self,
        *,
        tier: Tier,
        system: str,
        user: str,
        response_model: type[ModelT],
        cache_key_extra: object = None,
    ) -> ModelT:
        """One structured-output chat call, cached by (tier, system, user, schema, extra)."""
        model, price_in, price_out = _tier_model_and_prices(tier)
        namespace = "llm"
        key = make_key(model, system, user, response_model.__name__, cache_key_extra)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return response_model.model_validate(cached)

        self._check_budget()

        parsed: ModelT | None = None
        tokens_in = tokens_out = 0
        last_error: Exception | None = None
        for _attempt in range(2):
            response = self.client.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=response_model,
            )
            usage = response.usage
            # Every attempt is a real, billed OpenAI call, so accumulate across
            # retries rather than counting only the last one.
            tokens_in += usage.prompt_tokens if usage else 0
            tokens_out += usage.completion_tokens if usage else 0
            choice = response.choices[0].message
            if choice.refusal:
                last_error = StructuredOutputError(choice.refusal)
                continue
            parsed = choice.parsed
            if parsed is not None:
                break
            last_error = StructuredOutputError("model returned no parsed content")

        cost = (tokens_in / 1_000_000) * price_in + (tokens_out / 1_000_000) * price_out
        self.tracker.add(model=model, tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost)

        if parsed is None:
            raise StructuredOutputError(
                f"{model} failed to return a valid {response_model.__name__} after 2 attempts"
            ) from last_error

        self.cache.set(namespace, key, parsed.model_dump(mode="json"))

        if self.tracker.cost_usd > self.max_cost_per_run_usd:
            raise BudgetExceededError(
                f"Run spent ${self.tracker.cost_usd:.4f}, over the "
                f"${self.max_cost_per_run_usd:.2f} per-run cap, on this call. "
                "The result was cached; stopping the run."
            )

        return parsed

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, cached by (model, texts)."""
        model = settings.prices.embedding_model
        namespace = "embed"
        key = make_key(model, texts)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return cached

        self._check_budget()

        response = self.client.embeddings.create(model=model, input=texts)
        tokens_in = response.usage.prompt_tokens if response.usage else 0
        cost = (tokens_in / 1_000_000) * settings.prices.embedding_input_per_1m
        self.tracker.add(model=model, tokens_in=tokens_in, tokens_out=0, cost_usd=cost)

        vectors = [item.embedding for item in response.data]
        self.cache.set(namespace, key, vectors)

        if self.tracker.cost_usd > self.max_cost_per_run_usd:
            raise BudgetExceededError(
                f"Run spent ${self.tracker.cost_usd:.4f}, over the "
                f"${self.max_cost_per_run_usd:.2f} per-run cap, on this embedding call. "
                "The result was cached; stopping the run."
            )

        return vectors
