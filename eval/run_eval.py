"""Gold-list recall reporting (spec §10).

Runs expand -> retrieve -> rank (not extract/synthesize — recall only needs
paper ids, and skipping the later stages keeps eval cheap, see DECISIONS.md)
for each of the 3 fixed eval topics, and reports candidate-stage recall,
selected-stage recall, cost and runtime. `landscape eval` (cli.py) wraps
`report_eval` below.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from landscape.llm import LLMClient
from landscape.models import Paper
from landscape.pipeline.expand import expand_queries
from landscape.pipeline.rank import rank_papers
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


def report_eval(llm: LLMClient) -> dict[str, dict]:
    """Run expand + retrieve + rank for each of the 3 fixed eval topics and
    return, per topic: candidate-stage recall, selected-stage recall, pool
    sizes, cost and runtime (spec §10)."""
    arxiv_client = ArxivClient()
    s2_client = SemanticScholarClient()
    openalex_client = OpenAlexClient()

    results: dict[str, dict] = {}
    for topic_key, topic in TOPICS.items():
        gold_ids = {entry["paper_id"] for entry in load_gold(topic_key)}
        started = time.perf_counter()
        cost_before = llm.tracker.cost_usd

        queries = expand_queries(topic, llm)
        candidates: list[Paper] = retrieve_candidates(
            topic, queries, arxiv_client, s2_client, openalex_client, llm
        )
        candidate_ids = {p.paper_id for p in candidates}

        ranked, _embeddings = rank_papers(topic, queries, candidates, llm)
        selected_ids = {rp.paper_id for rp in ranked}

        results[topic_key] = {
            "candidate_recall": candidate_recall(gold_ids, candidate_ids),
            "selected_recall": candidate_recall(gold_ids, selected_ids),
            "n_candidates": len(candidates),
            "n_selected": len(selected_ids),
            "n_gold": len(gold_ids),
            "cost_usd": llm.tracker.cost_usd - cost_before,
            "runtime_s": time.perf_counter() - started,
        }
    return results


def main() -> None:
    llm = LLMClient()
    results = report_eval(llm)
    for topic_key, r in results.items():
        print(
            f"{topic_key}: candidate {r['candidate_recall']:.0%} ({r['n_candidates']} "
            f"candidates) · selected {r['selected_recall']:.0%} ({r['n_selected']} selected, "
            f"{r['n_gold']} gold) · ${r['cost_usd']:.4f} · {r['runtime_s']:.1f}s"
        )
    print(f"total cost: ${llm.tracker.cost_usd:.4f}")


if __name__ == "__main__":
    main()
