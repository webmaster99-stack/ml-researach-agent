from landscape.cache import DiskCache, make_key


def test_set_then_get_roundtrips(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set("http", "key-1", {"title": "Attention Is All You Need"})

    assert cache.get("http", "key-1") == {"title": "Attention Is All You Need"}


def test_get_missing_key_returns_none(tmp_path):
    cache = DiskCache(tmp_path)

    assert cache.get("http", "does-not-exist") is None


def test_contains(tmp_path):
    cache = DiskCache(tmp_path)
    assert ("llm", "abc") not in cache

    cache.set("llm", "abc", {"ok": True})

    assert ("llm", "abc") in cache


def test_different_namespaces_do_not_collide(tmp_path):
    cache = DiskCache(tmp_path)
    cache.set("http", "same-key", {"source": "http"})
    cache.set("llm", "same-key", {"source": "llm"})

    assert cache.get("http", "same-key") == {"source": "http"}
    assert cache.get("llm", "same-key") == {"source": "llm"}


def test_make_key_is_stable_regardless_of_dict_order():
    key_a = make_key({"a": 1, "b": 2})
    key_b = make_key({"b": 2, "a": 1})

    assert key_a == key_b


def test_make_key_distinguishes_different_input():
    assert make_key("topic", "RAG") != make_key("topic", "LoRA")
