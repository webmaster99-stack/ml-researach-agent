from datetime import UTC, datetime
from unittest.mock import MagicMock

from landscape.config import settings
from landscape.models import Paper, RankedPaper
from landscape.pipeline.rank import (
    _RerankItem,
    compute_final_scores,
    embedding_prefilter,
    llm_rerank,
    rank,
    rank_papers,
    rating_version,
    recent_cutoff_year,
    select_with_quotas,
)

CURRENT_YEAR = datetime.now(UTC).year


def make_paper(paper_id, title, *, year=None, citation_count=None, sources=None):
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract="abstract",
        url=f"https://x/{paper_id}",
        year=year,
        citation_count=citation_count,
        sources=sources or [],
    )


def make_ranked(paper_id, *, role="core_method", final_score=0.5, relevance=7.0):
    return RankedPaper(
        paper_id=paper_id, relevance=relevance, role=role, reason="r", final_score=final_score
    )


# --- embedding_prefilter -----------------------------------------------


def test_embedding_prefilter_sorts_by_similarity_and_caps_top_n():
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B"), make_paper("arxiv:3", "C")]
    llm = MagicMock()
    llm.embed.side_effect = [
        [[1.0, 0.0]],  # topic query vector
        [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],  # candidate vectors, in `papers` order
    ]

    kept, embeddings = embedding_prefilter("topic", ["topic"], papers, llm, top_n=2)

    assert [p.paper_id for p in kept] == ["arxiv:1", "arxiv:3"]
    assert set(embeddings) == {"arxiv:1", "arxiv:2", "arxiv:3"}


def test_embedding_prefilter_scores_a_zero_vector_as_dissimilar_instead_of_dividing_by_zero():
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    llm = MagicMock()
    llm.embed.side_effect = [
        [[1.0, 0.0]],
        [[0.0, 0.0], [0.5, 0.5]],  # the first paper has an all-zero embedding
    ]

    kept, _embeddings = embedding_prefilter("topic", ["topic"], papers, llm, top_n=2)

    assert [p.paper_id for p in kept] == ["arxiv:2", "arxiv:1"]


def test_embedding_prefilter_returns_empty_for_no_candidates():
    llm = MagicMock()

    kept, embeddings = embedding_prefilter("topic", ["topic"], [], llm, top_n=5)

    assert kept == []
    assert embeddings == {}
    llm.embed.assert_not_called()


def test_embedding_prefilter_boosts_highly_cited_papers_over_raw_similarity():
    # arxiv:1 has slightly higher raw similarity but no citations; arxiv:2
    # has lower similarity but a large citation count — the citation-boosted
    # pre-filter score must still rank arxiv:2 first (see DECISIONS.md).
    papers = [
        make_paper("arxiv:1", "A", citation_count=None),
        make_paper("arxiv:2", "B", citation_count=20000),
    ]
    llm = MagicMock()
    llm.embed.side_effect = [
        [[1.0, 0.0]],
        [[0.9, 0.1], [0.7, 0.3]],  # arxiv:1 sim=0.9, arxiv:2 sim=0.7
    ]

    kept, _embeddings = embedding_prefilter("topic", ["topic"], papers, llm, top_n=1)

    assert [p.paper_id for p in kept] == ["arxiv:2"]


def test_embedding_prefilter_keeps_snowballed_paper_in_top_60_percent_even_outside_top_n():
    # 5 candidates: "arxiv:3" is a snowballed paper ranked 3rd of 5 (top 60%
    # of the pool, cutoff = ceil(5*0.6) = 3), but outside a top_n of 2 — it
    # must still be kept. "arxiv:4" (rank 4, also snowballed) must not be.
    papers = [
        make_paper("arxiv:1", "A"),
        make_paper("arxiv:2", "B"),
        make_paper("arxiv:3", "C", sources=["snowball"]),
        make_paper("arxiv:4", "D", sources=["snowball"]),
        make_paper("arxiv:5", "E"),
    ]
    llm = MagicMock()
    llm.embed.side_effect = [
        [[1.0, 0.0]],
        [
            [1.0, 0.0],  # arxiv:1 -> sim 1.0 (rank 1)
            [0.9, 0.1],  # arxiv:2 -> rank 2
            [0.8, 0.2],  # arxiv:3 -> rank 3, snowballed, within top-60% cutoff
            [0.7, 0.3],  # arxiv:4 -> rank 4, snowballed, outside the cutoff
            [0.1, 0.9],  # arxiv:5 -> rank 5
        ],
    ]

    kept, _embeddings = embedding_prefilter("topic", ["topic"], papers, llm, top_n=2)

    kept_ids = {p.paper_id for p in kept}
    assert kept_ids == {"arxiv:1", "arxiv:2", "arxiv:3"}
    assert "arxiv:4" not in kept_ids  # rank 4 of 5 falls outside the top-60% cutoff (rank 3)


# --- llm_rerank -----------------------------------------------------------


def test_llm_rerank_batches_and_maps_results_by_paper_id():
    papers = [make_paper(f"arxiv:{i}", f"P{i}") for i in range(12)]
    llm = MagicMock()

    def fake_complete_structured(*, tier, system, user, response_model, cache_key_extra):
        batch_ids = [pid for pid in cache_key_extra if pid != "topic"]
        return response_model(
            papers=[
                _RerankItem(paper_id=pid, relevance=5.0, role="core_method", reason="ok")
                for pid in batch_ids
            ]
        )

    llm.complete_structured.side_effect = fake_complete_structured

    results = llm_rerank("topic", papers, llm)

    assert set(results) == {p.paper_id for p in papers}
    assert llm.complete_structured.call_count == 2  # 12 papers / batch size 10 -> 2 batches
    assert all(item.role == "core_method" for item in results.values())


def test_llm_rerank_defaults_missing_paper_to_tangential():
    papers = [make_paper("arxiv:1", "A")]
    llm = MagicMock()
    llm.complete_structured.return_value = MagicMock(papers=[])  # model rated nothing

    results = llm_rerank("topic", papers, llm)

    assert results["arxiv:1"].role == "tangential"
    assert results["arxiv:1"].relevance == 0.0


def test_llm_rerank_reuses_known_ratings_and_only_sends_new_papers():
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    known = {
        "arxiv:1": _RerankItem(paper_id="arxiv:1", relevance=9.0, role="foundational", reason="old")
    }
    llm = MagicMock()
    llm.complete_structured.return_value = MagicMock(
        papers=[_RerankItem(paper_id="arxiv:2", relevance=4.0, role="core_method", reason="new")]
    )

    results = llm_rerank("topic", papers, llm, known=known)

    assert list(results) == ["arxiv:1", "arxiv:2"]  # order of `papers`
    assert results["arxiv:1"].reason == "old"
    assert results["arxiv:2"].reason == "new"
    sent = llm.complete_structured.call_args.kwargs["user"]
    assert "arxiv:2" in sent
    assert "arxiv:1" not in sent


def test_llm_rerank_makes_no_llm_call_when_every_rating_is_known():
    papers = [make_paper("arxiv:1", "A")]
    known = {"arxiv:1": _RerankItem(paper_id="arxiv:1", relevance=9.0, role="survey", reason="r")}
    llm = MagicMock()

    llm_rerank("topic", papers, llm, known=known)

    llm.complete_structured.assert_not_called()


def test_rating_version_changes_with_the_rerank_model_but_is_stable_otherwise():
    v1 = rating_version()
    v2 = rating_version()
    assert v1 == v2  # same prompt, same model

    original_model = settings.prices.cheap_model
    try:
        settings.prices.cheap_model = "some-other-model"
        assert rating_version() != v1
    finally:
        settings.prices.cheap_model = original_model


def test_rank_returns_every_scored_paper_alongside_the_selection():
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    llm = MagicMock()
    llm.embed.side_effect = [[[1.0, 0.0]], [[1.0, 0.0], [0.9, 0.1]]]
    llm.complete_structured.return_value = MagicMock(
        papers=[
            _RerankItem(paper_id="arxiv:1", relevance=8.0, role="core_method", reason="ok"),
            _RerankItem(paper_id="arxiv:2", relevance=1.0, role="tangential", reason="off"),
        ]
    )

    result = rank("topic", ["topic"], papers, llm)

    assert [rp.paper_id for rp in result.selected] == ["arxiv:1"]  # tangential dropped
    assert {rp.paper_id for rp in result.scored} == {"arxiv:1", "arxiv:2"}
    assert set(result.embeddings) == {"arxiv:1", "arxiv:2"}


def test_rank_with_no_candidates_returns_an_empty_result_without_rating_anything():
    llm = MagicMock()

    result = rank("topic", ["topic"], [], llm)

    assert (result.selected, result.embeddings, result.scored) == ([], {}, [])
    llm.complete_structured.assert_not_called()


def test_rank_papers_returns_the_selection_and_embeddings_without_known_ratings():
    papers = [make_paper("arxiv:1", "A")]
    llm = MagicMock()
    llm.embed.side_effect = [[[1.0, 0.0]], [[1.0, 0.0]]]
    llm.complete_structured.return_value = MagicMock(
        papers=[_RerankItem(paper_id="arxiv:1", relevance=9.0, role="core_method", reason="ok")]
    )

    selected, embeddings = rank_papers("topic", ["topic"], papers, llm)

    assert [rp.paper_id for rp in selected] == ["arxiv:1"]
    assert embeddings == {"arxiv:1": [1.0, 0.0]}


def test_recent_cutoff_year_covers_the_current_and_previous_calendar_year():
    assert recent_cutoff_year(2026) == 2025


# --- compute_final_scores --------------------------------------------------


def test_compute_final_scores_weights_relevance_influence_and_recency():
    papers_by_id = {
        "arxiv:old": make_paper("arxiv:old", "Old", year=CURRENT_YEAR - 10, citation_count=1000),
        "arxiv:new": make_paper("arxiv:new", "New", year=CURRENT_YEAR, citation_count=1),
    }
    rerank_results = {
        "arxiv:old": _RerankItem(
            paper_id="arxiv:old", relevance=10.0, role="foundational", reason="r"
        ),
        "arxiv:new": _RerankItem(
            paper_id="arxiv:new", relevance=10.0, role="recent_advance", reason="r"
        ),
    }

    ranked = compute_final_scores(rerank_results, papers_by_id)
    by_id = {rp.paper_id: rp for rp in ranked}

    # Equal relevance for both; final_score must differ since influence/recency differ.
    assert by_id["arxiv:old"].final_score != by_id["arxiv:new"].final_score
    for rp in ranked:
        assert 0.0 <= rp.final_score <= 1.0


def test_compute_final_scores_handles_missing_year_without_crashing():
    papers_by_id = {"arxiv:1": make_paper("arxiv:1", "A", year=None)}
    rerank_results = {
        "arxiv:1": _RerankItem(paper_id="arxiv:1", relevance=8.0, role="core_method", reason="r")
    }

    ranked = compute_final_scores(rerank_results, papers_by_id)

    assert ranked[0].paper_id == "arxiv:1"
    assert ranked[0].final_score >= 0.0


# --- select_with_quotas -----------------------------------------------------


def test_select_with_quotas_drops_tangential_papers():
    papers_by_id = {
        "arxiv:1": make_paper("arxiv:1", "A", year=CURRENT_YEAR),
        "arxiv:2": make_paper("arxiv:2", "B", year=CURRENT_YEAR),
    }
    ranked = [
        make_ranked("arxiv:1", role="core_method", final_score=0.9),
        make_ranked("arxiv:2", role="tangential", final_score=0.8),
    ]

    selected = select_with_quotas(ranked, papers_by_id)

    assert [rp.paper_id for rp in selected] == ["arxiv:1"]


def test_select_with_quotas_fills_remaining_slots_by_final_score():
    n = 10
    papers_by_id = {
        f"arxiv:{i}": make_paper(f"arxiv:{i}", f"P{i}", year=CURRENT_YEAR - 5) for i in range(n)
    }
    # Scores descending with paper index, all core_method (no quota pull).
    ranked = [
        make_ranked(f"arxiv:{i}", role="core_method", final_score=1.0 - i * 0.01) for i in range(n)
    ]

    selected = select_with_quotas(ranked, papers_by_id)

    # Fewer eligible papers than selection_target/min -> all of them are kept.
    assert len(selected) == n
    assert selected[0].final_score >= selected[-1].final_score


def test_select_with_quotas_respects_survey_minimum():
    papers_by_id = {}
    ranked = []
    for i in range(5):
        pid = f"arxiv:core{i}"
        papers_by_id[pid] = make_paper(pid, f"C{i}", year=CURRENT_YEAR - 5)
        ranked.append(make_ranked(pid, role="core_method", final_score=0.9 - i * 0.01))
    survey_id = "arxiv:survey"
    papers_by_id[survey_id] = make_paper(survey_id, "Survey", year=CURRENT_YEAR - 5)
    ranked.append(make_ranked(survey_id, role="survey", final_score=0.1))  # lowest score

    selected = select_with_quotas(ranked, papers_by_id)

    assert survey_id in {rp.paper_id for rp in selected}
    assert settings.survey_quota_min >= 1


def test_select_with_quotas_never_exceeds_selection_max():
    n = settings.selection_max + 20
    papers_by_id = {
        f"arxiv:{i}": make_paper(f"arxiv:{i}", f"P{i}", year=CURRENT_YEAR) for i in range(n)
    }
    ranked = [
        make_ranked(f"arxiv:{i}", role="foundational", final_score=1.0 - i * 0.001)
        for i in range(n)
    ]

    selected = select_with_quotas(ranked, papers_by_id)

    assert len(selected) <= settings.selection_max
