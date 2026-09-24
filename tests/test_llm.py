from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from landscape.cache import DiskCache
from landscape.llm import BudgetExceededError, CostTracker, LLMClient, StructuredOutputError


class DummySchema(BaseModel):
    queries: list[str]


def fake_parse_response(parsed, tokens_in=100, tokens_out=50, refusal=None):
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_client(tmp_path, openai_mock=None, max_cost_per_run_usd=0.25):
    return LLMClient(
        client=openai_mock or MagicMock(),
        cache=DiskCache(tmp_path),
        tracker=CostTracker(),
        max_cost_per_run_usd=max_cost_per_run_usd,
    )


def test_complete_structured_calls_openai_and_tracks_cost(tmp_path):
    openai_mock = MagicMock()
    parsed = DummySchema(queries=["RAG", "retrieval augmented generation"])
    openai_mock.chat.completions.parse.return_value = fake_parse_response(parsed)
    client = make_client(tmp_path, openai_mock)

    result = client.complete_structured(
        tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
    )

    assert result == parsed
    assert client.tracker.tokens_in == 100
    assert client.tracker.tokens_out == 50
    assert client.tracker.cost_usd > 0
    openai_mock.chat.completions.parse.assert_called_once()


def test_complete_structured_second_call_is_served_from_cache(tmp_path):
    openai_mock = MagicMock()
    parsed = DummySchema(queries=["RAG"])
    openai_mock.chat.completions.parse.return_value = fake_parse_response(parsed)
    client = make_client(tmp_path, openai_mock)

    first = client.complete_structured(
        tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
    )
    cost_after_first = client.tracker.cost_usd
    second = client.complete_structured(
        tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
    )

    assert first == second == parsed
    assert client.tracker.cost_usd == cost_after_first
    openai_mock.chat.completions.parse.assert_called_once()


def test_complete_structured_retries_once_then_raises_on_repeated_failure(tmp_path):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(
        None, tokens_in=100, tokens_out=50
    )
    client = make_client(tmp_path, openai_mock)

    with pytest.raises(StructuredOutputError):
        client.complete_structured(
            tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
        )

    assert openai_mock.chat.completions.parse.call_count == 2
    # Both attempts were real, billed calls — tokens/cost must accumulate, not
    # be overwritten by the last attempt only.
    assert client.tracker.tokens_in == 200
    assert client.tracker.tokens_out == 100


def test_complete_structured_bills_failed_first_attempt_when_retry_succeeds(tmp_path):
    openai_mock = MagicMock()
    parsed = DummySchema(queries=["RAG"])
    openai_mock.chat.completions.parse.side_effect = [
        fake_parse_response(None, tokens_in=100, tokens_out=50),
        fake_parse_response(parsed, tokens_in=80, tokens_out=40),
    ]
    client = make_client(tmp_path, openai_mock)

    result = client.complete_structured(
        tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
    )

    assert result == parsed
    assert openai_mock.chat.completions.parse.call_count == 2
    assert client.tracker.tokens_in == 180
    assert client.tracker.tokens_out == 90


def test_complete_structured_stops_before_call_when_already_over_budget(tmp_path):
    openai_mock = MagicMock()
    client = make_client(tmp_path, openai_mock, max_cost_per_run_usd=0.01)
    client.tracker.add(model="gpt-5-nano", tokens_in=1, tokens_out=1, cost_usd=0.02)

    with pytest.raises(BudgetExceededError):
        client.complete_structured(
            tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
        )

    openai_mock.chat.completions.parse.assert_not_called()


def test_complete_structured_raises_when_call_pushes_run_over_cap(tmp_path):
    openai_mock = MagicMock()
    parsed = DummySchema(queries=["RAG"])
    # Huge token counts so a single call blows well past a tiny cap.
    openai_mock.chat.completions.parse.return_value = fake_parse_response(
        parsed, tokens_in=10_000_000, tokens_out=10_000_000
    )
    client = make_client(tmp_path, openai_mock, max_cost_per_run_usd=0.01)

    with pytest.raises(BudgetExceededError):
        client.complete_structured(
            tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
        )

    # The over-cap result is still cached so the spend isn't wasted on a retry.
    second_client = make_client(tmp_path, MagicMock(), max_cost_per_run_usd=0.01)
    cached = second_client.complete_structured(
        tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
    )
    assert cached == parsed


def test_a_model_refusal_is_retried_once_then_raises_chained_to_the_refusal(tmp_path):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(
        None, refusal="I can't help with that"
    )
    client = make_client(tmp_path, openai_mock)

    with pytest.raises(StructuredOutputError) as excinfo:
        client.complete_structured(
            tier="cheap", system="sys", user="topic: RAG", response_model=DummySchema
        )

    assert "can't help" in str(excinfo.value.__cause__)
    assert openai_mock.chat.completions.parse.call_count == 2


def test_embed_stops_before_calling_when_already_over_budget(tmp_path):
    openai_mock = MagicMock()
    client = make_client(tmp_path, openai_mock, max_cost_per_run_usd=0.01)
    client.tracker.add(model="gpt-5-nano", tokens_in=1, tokens_out=1, cost_usd=0.02)

    with pytest.raises(BudgetExceededError):
        client.embed(["paper one"])

    openai_mock.embeddings.create.assert_not_called()


def test_embed_raises_when_the_call_pushes_the_run_over_the_cap_but_caches_the_result(tmp_path):
    openai_mock = MagicMock()
    openai_mock.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2])],
        usage=SimpleNamespace(prompt_tokens=1_000_000_000),
    )
    client = make_client(tmp_path, openai_mock, max_cost_per_run_usd=0.01)

    with pytest.raises(BudgetExceededError, match="cached"):
        client.embed(["paper one"])

    # The paid-for vectors were cached, so a later run doesn't pay again.
    fresh = make_client(tmp_path, MagicMock(), max_cost_per_run_usd=0.01)
    assert fresh.embed(["paper one"]) == [[0.1, 0.2]]


def test_embed_calls_openai_and_caches(tmp_path):
    openai_mock = MagicMock()
    openai_mock.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2]), SimpleNamespace(embedding=[0.3, 0.4])],
        usage=SimpleNamespace(prompt_tokens=20),
    )
    client = make_client(tmp_path, openai_mock)

    vectors = client.embed(["paper one", "paper two"])
    vectors_again = client.embed(["paper one", "paper two"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert vectors_again == vectors
    assert client.tracker.cost_usd > 0
    openai_mock.embeddings.create.assert_called_once()


def test_default_openai_client_has_an_explicit_timeout_and_retry_limit(monkeypatch):
    created = {}
    monkeypatch.setattr("landscape.llm.OpenAI", lambda **kwargs: created.update(kwargs) or "client")
    monkeypatch.setattr("landscape.llm.settings.openai_timeout_seconds", 42.0)
    monkeypatch.setattr("landscape.llm.settings.openai_max_retries", 1)

    assert LLMClient().client == "client"

    assert created["timeout"] == 42.0
    assert created["max_retries"] == 1


def test_a_request_timeout_propagates_and_is_not_cached_or_billed(tmp_path):
    import httpx
    from openai import APITimeoutError

    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = APITimeoutError(
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    client = make_client(tmp_path, openai_mock)

    with pytest.raises(APITimeoutError):
        client.complete_structured(tier="cheap", system="s", user="u", response_model=DummySchema)

    assert client.tracker.cost_usd == 0.0
    assert client.tracker.calls == []
