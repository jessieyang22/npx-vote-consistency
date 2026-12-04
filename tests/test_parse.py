from pathlib import Path

from npxvote.parse import iter_votes, parse_cover

FX = Path(__file__).parent / "fixtures"


def test_cover_series():
    c = parse_cover((FX / "sample_primary_doc.xml").read_bytes())
    assert c["series_id"] == "S000002087"
    assert "Growth Stock" in c["series_name"]
    assert c["period"] == "06/30/2026"


def test_real_sample_prefixed_namespace():
    rows = list(iter_votes(FX / "sample_proxytable.xml"))
    assert 10 <= len(rows) <= 14
    r = rows[0]
    assert r["issuer"] == "Snowflake Inc."
    assert r["cusip"] == "833445109"
    assert r["meeting_date"] == "07/02/2025"
    assert r["categories"] == ["DIRECTOR ELECTIONS"]
    assert r["votes"] == [("FOR", "FOR", 1405888.0)]
    assert r["series"] == "S000002087"
    cats = {c for r in rows for c in r["categories"]}
    assert "DIRECTOR ELECTIONS" in cats and "SECTION 14A SAY-ON-PAY VOTES" in cats
    assert {r["vote_source"] for r in rows} <= {"ISSUER", "SECURITY HOLDER"}


def test_default_namespace_multi_line_and_multi_category():
    rows = list(iter_votes(FX / "sample_default_ns.xml"))
    assert len(rows) == 3
    assert rows[2]["categories"] == ["OTHER SOCIAL ISSUES", "CORPORATE GOVERNANCE"]
    assert len(rows[2]["votes"]) == 2
    assert rows[2]["vote_source"] == "SECURITY HOLDER"
