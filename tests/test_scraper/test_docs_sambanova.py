"""Only SambaCloud's Free Tier table can populate free metadata."""

from pathlib import Path

import pytest
import responses

from scripts.sources.docs.sambanova import URL, SambaNovaDocs

pytest.importorskip("bs4")


@responses.activate
def test_sambanova_free_limits_exclude_developer_table(fixtures_dir: Path):
    html = (fixtures_dir / "sambanova_apis.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200, content_type="text/html")

    evidence = {item.model_id: item for item in SambaNovaDocs().fetch()}

    assert set(evidence) == {"sambanova/gpt-oss-120b", "sambanova/gemma-4-31B-it"}
    for item in evidence.values():
        assert item.is_free is True
        assert item.confidence == "high"
        assert item.source == "sambanova-docs"
        assert item.limits == {
            "requests_per_minute": 20,
            "requests_per_day": 20,
            "tokens_per_day": 200000,
        }
