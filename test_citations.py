"""Tests for the citation check. No network or API key needed.

Run with:  python -m pytest test_citations.py
"""
import os

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

from flow import normalize_url, unverified_citations  # noqa: E402

FETCHED = {
    "https://www.python.org/downloads/release/python-3140/",
    "https://en.wikipedia.org/wiki/Python_(programming_language)",
}

def test_fetched_url_passes():
    answer = "See https://www.python.org/downloads/release/python-3140/ for details."
    assert unverified_citations(answer, FETCHED) == []

def test_trivial_differences_pass():
    # no www, no trailing slash, trailing sentence punctuation, markdown link
    answer = "Source: [release](https://python.org/downloads/release/python-3140)."
    assert unverified_citations(answer, FETCHED) == []

def test_url_cut_at_parenthesis_passes():
    answer = "From https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert unverified_citations(answer, FETCHED) == []

def test_unfetched_url_is_flagged():
    answer = (
        "Released in October (https://www.python.org/downloads/release/python-3140/), "
        "confirmed by https://example.com/made-up-article."
    )
    assert unverified_citations(answer, FETCHED) == ["https://example.com/made-up-article"]

def test_same_site_different_page_is_flagged():
    answer = "See https://www.python.org/downloads/release/python-3150/"
    assert unverified_citations(answer, FETCHED) == [
        "https://www.python.org/downloads/release/python-3150/"
    ]

def test_duplicates_reported_once():
    answer = "https://a.example/x and again https://a.example/x"
    assert unverified_citations(answer, FETCHED) == ["https://a.example/x"]

def test_answer_without_urls_passes():
    assert unverified_citations("No sources were needed.", FETCHED) == []

def test_normalize_keeps_query():
    assert normalize_url("https://Example.com/a/?id=2") == "example.com/a?id=2"
