"""Gold-list recall reporting (spec §10).

Runs expand -> retrieve -> rank (not extract/synthesize — recall only needs
paper ids, and skipping the later stages keeps eval cheap, see DECISIONS.md)
for each of the 3 fixed eval topics, and reports candidate-stage recall,
selected-stage recall, cost and runtime. `landscape eval` (cli.py) wraps
`report_eval` below.

`report_grounding` is the on-demand `--grounding` spot-check (spec §10): for
10 random selected papers per topic, extract them and ask a cheap LLM judge
whether every claim is supported by the abstract.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import yaml
from pydantic import BaseModel

from landscape.llm import LLMClient
from landscape.models import Extraction, Paper
from landscape.pipeline.expand import expand_queries
from landscape.pipeline.extract import extract_paper
from landscape.pipeline.rank import rank_papers
from landscape.pipeline.retrieve import retrieve_candidates
from landscape.prompts import load as load_prompt
from landscape.sources.arxiv import ArxivClient
from landscape.sources.openalex import OpenAlexClient
from landscape.sources.semantic_scholar import SemanticScholarClient

GOLD_DIR = Path(__file__).parent / "gold"
GROUNDING_SAMPLE_SIZE = 10
_JUDGE_SYSTEM = (
    "You judge whether an extracted summary of an ML paper is fully supported by the "
    "paper's abstract."
)
_JUDGE_TEMPLATE = load_prompt("grounding_judge.md")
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


class _GroundingVerdict(BaseModel):
    supported: bool
    unsupported_claims: list[str] = []


def judge_extraction(paper: Paper, extraction: Extraction, llm: LLMClient) -> _GroundingVerdict:
    return llm.complete_structured(
        tier="cheap",
        system=_JUDGE_SYSTEM,
        user=_JUDGE_TEMPLATE.format(
            title=paper.title,
            abstract=paper.abstract,
            problem=extraction.problem,
            method=extraction.method,
            results=extraction.results,
            contribution=extraction.contribution,
        ),
        response_model=_GroundingVerdict,
        cache_key_extra=paper.paper_id,
    )


def grounding_spot_check(
    papers: list[Paper], llm: LLMClient, n: int = GROUNDING_SAMPLE_SIZE, seed: int = 0
) -> dict:
    """Extract `n` randomly sampled papers (all of them if fewer) and have the
    cheap judge check each extraction against its abstract. The sample is
    seeded so a re-run picks the same papers — and, with the disk cache, costs
    nothing — see DECISIONS.md."""
    sample = random.Random(seed).sample(papers, k=min(n, len(papers)))
    failures: list[dict] = []
    for paper in sample:
        verdict = judge_extraction(paper, extract_paper(paper, llm), llm)
        if not verdict.supported:
            failures.append({"paper_id": paper.paper_id, "claims": verdict.unsupported_claims})
    n_checked = len(sample)
    return {
        "n_checked": n_checked,
        "n_supported": n_checked - len(failures),
        "pass_rate": (n_checked - len(failures)) / n_checked if n_checked else 0.0,
        "failures": failures,
    }


def report_grounding(llm: LLMClient, eval_results: dict[str, dict]) -> dict[str, dict]:
    """Run the grounding spot-check on the selected papers `report_eval`
    already produced (no second retrieval/rank pass), one result per topic."""
    return {
        topic_key: grounding_spot_check(result["selected"], llm)
        for topic_key, result in eval_results.items()
    }


def report_eval(llm: LLMClient) -> dict[str, dict]:
    """Run expand + retrieve + rank for each of the 3 fixed eval topics and
    return, per topic: candidate-stage recall, selected-stage recall, pool
    sizes, cost and runtime (spec §10), plus the selected `Paper`s under
    `"selected"` so `report_grounding` can reuse them."""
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
        candidates_by_id = {p.paper_id: p for p in candidates}

        results[topic_key] = {
            "candidate_recall": candidate_recall(gold_ids, candidate_ids),
            "selected_recall": candidate_recall(gold_ids, selected_ids),
            "n_candidates": len(candidates),
            "n_selected": len(selected_ids),
            "n_gold": len(gold_ids),
            "selected": [candidates_by_id[rp.paper_id] for rp in ranked],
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
