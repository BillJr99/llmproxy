"""Groq docs scraper: extract plain-<td> model ids and rpm/rpd/tpm/tpd (K/M suffixes)."""

from __future__ import annotations

from pathlib import Path

import pytest
import responses

pytest.importorskip("bs4")  # docs scrapers parse HTML with BeautifulSoup

from scripts.sources.docs.groq import URL, GroqDocs


@responses.activate
def test_groq_models_extracted(fixtures_dir: Path):
    html = (fixtures_dir / "groq_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200)
    evs = {e.model_id: e for e in GroqDocs().fetch()}
    assert "groq/llama-3.3-70b-versatile" in evs
    assert "groq/llama-3.1-8b-instant" in evs
    assert "groq/gemma2-9b-it" in evs
    # Rate-limit header table must NOT be parsed as a model.
    assert "groq/retry-after" not in evs
    assert "groq/429 too many requests" not in evs


@responses.activate
def test_groq_limits_extracted(fixtures_dir: Path):
    """Limits use K/M shorthand in the fixture; scraper must expand them.

    Request limits are capped at the Free plan's 10/min and 100/day per model
    (from 2026-12-14); token limits pass through unchanged."""
    html = (fixtures_dir / "groq_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200)
    evs = {e.model_id: e for e in GroqDocs().fetch()}
    lim = evs["groq/llama-3.3-70b-versatile"].limits
    assert lim["requests_per_minute"] == 10       # table says 30
    assert lim["requests_per_day"] == 100         # table says "1K"
    assert lim["tokens_per_minute"] == 12000      # "12K"
    assert lim["tokens_per_day"] == 100000        # "100K"


@responses.activate
def test_groq_k_suffix_parsed(fixtures_dir: Path):
    """500K → 500000; 14.4K is parsed, then capped at the Free plan's 100/day."""
    html = (fixtures_dir / "groq_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200)
    evs = {e.model_id: e for e in GroqDocs().fetch()}
    lim = evs["groq/llama-3.1-8b-instant"].limits
    assert lim["requests_per_day"] == 100         # "14.4K", capped
    assert lim["tokens_per_day"] == 500000        # "500K"


@responses.activate
def test_groq_all_evidence_high_confidence_is_free(fixtures_dir: Path):
    html = (fixtures_dir / "groq_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200)
    evs = GroqDocs().fetch()
    assert evs
    for e in evs:
        assert e.is_free is True
        assert e.confidence == "high"
        assert e.source == "groq-docs"


@responses.activate
def test_groq_request_limits_never_exceed_free_plan_caps(fixtures_dir: Path):
    html = (fixtures_dir / "groq_rate_limits.html").read_text()
    responses.add(responses.GET, URL, body=html, status=200)
    evs = GroqDocs().fetch()
    assert evs
    for e in evs:
        if e.limits is None:
            continue
        rpm, rpd = e.limits["requests_per_minute"], e.limits["requests_per_day"]
        assert rpm is None or rpm <= 10, e.model_id
        assert rpd is None or rpd <= 100, e.model_id


def test_groq_cap_helper_keeps_lower_values_and_none():
    from scripts.sources.docs.groq import _cap
    assert _cap(None, 10) is None
    assert _cap(3, 10) == 3
    assert _cap(30, 10) == 10
