"""Tests for eval_pipeline.data_source.JsonDataSource (Task 2).

Uses tiny temp JSON fixtures: no browser, no network.
"""

import json

import pytest

from eval_pipeline import JsonDataSource, WebsiteCase
from eval_pipeline.constants import DEFAULT_SOURCE_PATH


def _write_json(tmp_path, data):
    path = tmp_path / "source.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_loads_records_and_expands_instructions(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {
                "url": "https://youtube.com/",
                "lang": "english",
                "type": "multimedia",
                "actions": ["Click a video", "Search for 'funny cat'"],
            }
        ],
    )
    cases = JsonDataSource(path).load()
    assert len(cases) == 1
    case = cases[0]
    assert isinstance(case, WebsiteCase)
    assert case.url == "https://youtube.com/"
    # lang/type land in the free-form tags map, not dedicated fields.
    assert case.tags == {"lang": "english", "type": "multimedia"}
    assert case.instructions == ["Click a video", "Search for 'funny cat'"]


def test_arbitrary_tag_keys_are_collected(tmp_path):
    # Any non-reserved key becomes a tag, including ones the pipeline has never
    # heard of.
    path = _write_json(
        tmp_path,
        [
            {
                "url": "https://a.com/",
                "actions": ["x"],
                "lang": "slovak",
                "region": "eu",
                "difficulty": "hard",
            }
        ],
    )
    case = JsonDataSource(path).load()[0]
    assert case.tags == {"lang": "slovak", "region": "eu", "difficulty": "hard"}


def test_skips_empty_action_records(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {"url": "https://a.com/", "actions": []},
            {"url": "https://b.com/", "actions": ["Do thing"]},
            {"url": "https://c.com/"},  # no actions key at all
        ],
    )
    cases = JsonDataSource(path).load()
    assert [c.url for c in cases] == ["https://b.com/"]


def test_skips_records_without_url(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {"actions": ["Do thing"]},  # no url
            {"url": "https://b.com/", "actions": ["Do thing"]},
        ],
    )
    cases = JsonDataSource(path).load()
    assert [c.url for c in cases] == ["https://b.com/"]


def test_max_sites_truncates_after_skipping(tmp_path):
    path = _write_json(
        tmp_path,
        [
            {"url": "https://a.com/", "actions": []},  # skipped
            {"url": "https://b.com/", "actions": ["x"]},
            {"url": "https://c.com/", "actions": ["y"]},
            {"url": "https://d.com/", "actions": ["z"]},
        ],
    )
    cases = JsonDataSource(path, max_sites=2).load()
    # Empty 'a' is skipped first, then the first 2 of the remaining are kept.
    assert [c.url for c in cases] == ["https://b.com/", "https://c.com/"]


def test_max_sites_none_returns_all(tmp_path):
    path = _write_json(
        tmp_path,
        [{"url": f"https://s{i}.com/", "actions": ["x"]} for i in range(5)],
    )
    assert len(JsonDataSource(path, max_sites=None).load()) == 5


def test_missing_tags_default_to_empty(tmp_path):
    path = _write_json(tmp_path, [{"url": "https://a.com/", "actions": ["x"]}])
    case = JsonDataSource(path).load()[0]
    assert case.tags == {}


def test_non_list_json_raises(tmp_path):
    path = _write_json(tmp_path, {"url": "https://a.com/", "actions": ["x"]})
    with pytest.raises(ValueError):
        JsonDataSource(path).load()


def test_default_source_path_loads(tmp_path):
    # The real bundled dataset should load and expand to multiple cases, each
    # carrying at least one instruction.
    cases = JsonDataSource(DEFAULT_SOURCE_PATH).load()
    assert len(cases) > 0
    assert all(c.instructions for c in cases)
    assert all(c.url for c in cases)
