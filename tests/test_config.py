from landscape.cache import DEFAULT_CACHE_DIR, DiskCache
from landscape.config import REPO_ROOT, Settings, settings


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


# --- paths are anchored to the repo root, not the cwd -------------------------


def test_repo_root_is_the_checkout_containing_pyproject():
    assert (REPO_ROOT / "pyproject.toml").exists()
    assert (REPO_ROOT / "src" / "landscape" / "config.py").exists()


def test_env_file_is_an_absolute_path_under_the_repo_root():
    env_file = Settings.model_config["env_file"]

    assert env_file == REPO_ROOT / ".env"
    assert env_file.is_absolute()


def test_relative_sqlite_url_is_anchored_to_the_repo_root_not_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    url = Settings(database_url="sqlite:///./landscape.db").database_url

    assert url == "sqlite:///" + (REPO_ROOT / "landscape.db").as_posix()
    assert tmp_path.as_posix() not in url


def test_default_database_url_is_anchored_when_env_does_not_set_it(tmp_path, monkeypatch):
    # Defaults skip validation unless validate_default is on; isolate from the real .env.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    url = Settings(_env_file=None).database_url

    assert url == "sqlite:///" + (REPO_ROOT / "landscape.db").as_posix()


def test_absolute_memory_and_non_sqlite_database_urls_are_left_alone(tmp_path):
    absolute = f"sqlite:///{(tmp_path / 'x.db').as_posix()}"
    driver_url = "postgresql+psycopg2://user:pw@host:5432/db"
    for url in (absolute, "sqlite:///:memory:", driver_url):
        assert Settings(database_url=url).database_url == url


def test_plain_postgres_urls_are_pointed_at_the_psycopg_3_driver():
    for scheme in ("postgres", "postgresql"):
        url = Settings(database_url=f"{scheme}://u:pw@host:5432/db?sslmode=require").database_url
        assert url == "postgresql+psycopg://u:pw@host:5432/db?sslmode=require"


def test_default_cache_dir_is_under_the_repo_root_regardless_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert DEFAULT_CACHE_DIR == REPO_ROOT / ".cache"
    # Resolve where an entry would go without writing anything to the real cache.
    assert DiskCache()._path("llm", "k").is_relative_to(REPO_ROOT / ".cache")


def test_openai_timeout_is_bounded_well_below_the_sdk_default():
    assert 0 < settings.openai_timeout_seconds <= 300  # SDK default is 600
    assert settings.openai_max_retries <= 2
