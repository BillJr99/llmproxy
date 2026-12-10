"""Cerebras offers a one-time Free Trial credit, not a recurring free tier."""

from pathlib import Path

import pytest
import responses

from scripts.sources.docs.cerebras import URL, CerebrasDocs

pytest.importorskip("bs4")


@responses.activate
def test_cerebras_free_trial_table_is_negative_evidence(fixtures_dir: Path):
    html = (fixtures_dir / "cerebras_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200, content_type="text/html")

    evidence = {item.model_id: item for item in CerebrasDocs().fetch()}

    # Footnote markers are stripped; only the first (Free Trial) table is read.
    assert set(evidence) == {"cerebras/gpt-oss-120b", "cerebras/qwen-3.8-27b"}
    for item in evidence.values():
        assert item.is_free is False
        assert item.confidence == "high"
        assert item.source == "cerebras-docs"


@responses.activate
def test_cerebras_unlabelled_first_table_stays_free():
    html = (
        "<h2>Limits by Tier</h2><table><tr><th>Model</th><th>RPM</th></tr>"
        "<tr><td>llama3.1-8b</td><td>30</td></tr></table>"
    )
    responses.add(responses.GET, URL, body=html, status=200, content_type="text/html")

    evidence = CerebrasDocs().fetch()

    assert [(e.model_id, e.is_free) for e in evidence] == [("cerebras/llama3.1-8b", True)]
