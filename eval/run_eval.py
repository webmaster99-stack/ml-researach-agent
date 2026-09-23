"""Gold-list recall reporting (spec §10).

M2 only needs candidate-stage recall — the M2 acceptance criterion in
research-landscape-plan.md §9. Selected-stage recall needs M3's ranking and
quotas, and lands with the full `landscape eval` CLI command then (see
DECISIONS.md); this module is run directly (`uv run python -m eval.run_eval`)
in the meantime.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from landscape.llm import LLMClient
from landscape.models import Paper
from landscape.pipeline.expand import expand_queries
from landscape.pipeline.retrieve import retrieve_candidates
from landscape.sources.arxiv import ArxivClient
from landscape.sources.openalex import OpenAlexClient
from landscape.sources.semantic_scholar import SemanticScholarClient

GOLD_DIR = Path(__file__).parent / "gold"
TOPICS = {
    "rag": "RAG",
    "peft": "LoRA / parameter-efficient fine-tuning",
    "diffusion": "diffusion models",
}


def load_gold(topic_key: str) -> list[dict]:
    path = GOLD_DIR / f"{topic_key}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def candidate_recall(gold_ids: set[str], candidate_ids: set[str]) -> float:
    """Fraction of `gold_ids` present in `candidate_ids`."""
    if not gold_ids:
        return 0.0
    return len(gold_ids & candidate_ids) / len(gold_ids)


def report_candidate_recall(llm: LLMClient) -> dict[str, tuple[float, list[Paper]]]:
    """Run expand + retrieve for each of the 3 fixed eval topics and return
    each topic's candidate-stage recall and candidate pool."""
    arxiv_client = ArxivClient()
    s2_client = SemanticScholarClient()
    openalex_client = OpenAlexClient()

    results: dict[str, tuple[float, list[Paper]]] = {}
    for topic_key, topic in TOPICS.items():
        gold_ids = {entry["paper_id"] for entry in load_gold(topic_key)}

        queries = expand_queries(topic, llm)
        candidates = retrieve_candidates(
            topic, queries, arxiv_client, s2_client, openalex_client, llm
        )
        candidate_ids = {p.paper_id for p in candidates}

        results[topic_key] = (candidate_recall(gold_ids, candidate_ids), candidates)
    return results


def main() -> None:
    llm = LLMClient()
    results = report_candidate_recall(llm)
    for topic_key, (recall, candidates) in results.items():
        n_gold = len(load_gold(topic_key))
        print(
            f"{topic_key}: {recall:.0%} candidate-stage recall "
            f"({len(candidates)} candidates, {n_gold} gold papers)"
        )
    print(f"total cost: ${llm.tracker.cost_usd:.4f}")


if __name__ == "__main__":
    main()
