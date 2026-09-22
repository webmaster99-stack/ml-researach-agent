from landscape.config import Settings


def test_ranking_weights_sum_to_one():
    settings = Settings()

    total = settings.relevance_weight + settings.influence_weight + settings.recency_weight

    assert total == 1.0


def test_selection_target_within_min_max_range():
    settings = Settings()

    assert settings.selection_min <= settings.selection_target <= settings.selection_max


def test_max_cost_per_run_is_below_total_budget():
    settings = Settings()

    assert settings.max_cost_per_run_usd < settings.total_budget_usd
