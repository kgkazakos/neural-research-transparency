import json

from neural_research_transparency import labels


def test_cache_is_read_without_network_and_written_after_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("NRT_CACHE", str(tmp_path))
    lab = labels.Labels("m/src", fetch=True)
    monkeypatch.setattr(lab, "_fetch_one", lambda i: {5: "lists", 6: None}[i])
    lab.prefetch([5, 6, 5])
    assert lab.get(5) == "lists" and lab.get(6) == "" and lab.failed == 1
    again = labels.Labels("m/src", fetch=False)
    assert again.get(5) == "lists"
    assert json.loads((tmp_path / "neuronpedia" / "m__src.json").read_text()) == {"5": "lists"}


def test_fetching_off_never_calls_out(tmp_path, monkeypatch):
    monkeypatch.setenv("NRT_CACHE", str(tmp_path))
    lab = labels.Labels("m/src", fetch=False)
    monkeypatch.setattr(lab, "_fetch_one", lambda i: (_ for _ in ()).throw(AssertionError("fetched")))
    lab.prefetch([1, 2])
    assert lab.get(1) == ""


def test_env_switch_and_urls(monkeypatch):
    monkeypatch.setenv("NRT_NO_LABELS", "1")
    assert not labels.fetching_default()
    monkeypatch.delenv("NRT_NO_LABELS")
    assert labels.fetching_default()
    assert labels.feature_url("g/s", 9) == "https://www.neuronpedia.org/g/s/9"
    assert labels.feature_url("", 9) is None
