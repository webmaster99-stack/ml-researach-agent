from types import SimpleNamespace
from unittest.mock import MagicMock

from landscape.cache import DiskCache
from landscape.llm import CostTracker, LLMClient
from landscape.pipeline.expand import _QueryExpansion, expand_queries


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=30)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_llm(tmp_path, queries):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(
        _QueryExpansion(queries=queries)
    )
    return LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())


def test_expand_queries_includes_raw_topic_first(tmp_path):
    llm = make_llm(tmp_path, ["retrieval augmented generation", "dense retrieval"])

    queries = expand_queries("RAG", llm)

    assert queries[0] == "RAG"
    assert "retrieval augmented generation" in queries
    assert "dense retrieval" in queries


def test_expand_queries_dedupes_case_insensitively(tmp_path):
    llm = make_llm(tmp_path, ["RAG", "rag", "  ", "dense retrieval"])

    queries = expand_queries("RAG", llm)

    assert queries == ["RAG", "dense retrieval"]
