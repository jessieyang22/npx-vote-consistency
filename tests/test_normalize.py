from pathlib import Path

import pandas as pd

from npxvote.match import assign_items, director_key
from npxvote.normalize import add_source, collapse, norm_date, norm_vote, topic_of, with_management_flag
from npxvote.parse import iter_votes

FX = Path(__file__).parent / "fixtures"


def test_norm_vote():
    assert norm_vote("For") == "FOR"
    assert norm_vote("1 YEAR") == "ONE YEAR" and norm_vote("ONE  YEAR") == "ONE YEAR" and norm_vote("1.0") == "ONE YEAR"
    assert norm_vote("Takenoaction") is None and norm_vote("NONE") is None and norm_vote("") is None
    assert norm_vote("Withhold") == "WITHHOLD"


def test_norm_date_handles_both_formats():
    assert norm_date("7/2/2025") == "2025-07-02"
    assert norm_date("07/02/2025") == "2025-07-02"


def test_topic_priority():
    assert topic_of(["CORPORATE GOVERNANCE", "OTHER SOCIAL ISSUES"]) == "social_other"
    assert topic_of(["DIRECTOR ELECTIONS", "DIVERSITY, EQUITY, AND INCLUSION"]) == "director"
    assert topic_of([]) == "other"


def test_collapse_merges_lines_by_shares_and_drops_no_action():
    df = collapse("X", iter_votes(FX / "sample_default_ns.xml"))
    assert len(df) == 2
    sop = df[df.topic == "say_on_pay"].iloc[0]
    assert sop["how"] == "FOR" and sop["mixed"] == 1 and sop["meeting_date"] == "2026-06-25"
    shp = df[df.topic == "social_other"].iloc[0]
    assert shp["how"] == "FOR"          # take-no-action line ignored
    assert shp["vote_source"] == "SECURITY HOLDER"


def test_director_key_handles_wording_variants():
    assert director_key("Elect Director Kelly A. Kramer") == "kramer"
    assert director_key("Election of Class II Directors for terms expiring in 2028: Kelly A. Kramer") == "kramer"
    assert director_key("1a. Elect John Smith Jr. (Withhold)") == "smith"


def _row(manager, desc, how, rec, topic="director", src="ISSUER", shares=1.0):
    return dict(manager=manager, issuer="Z", cusip="9", meeting_date="2026-01-01", description=desc, topic=topic,
                vote_source=src, how=how, stance="AGAINST" if how == "WITHHOLD" else how, mgmt_rec=rec, shares=shares)


def test_matching_across_wording_and_source_borrowing():
    rows = [_row("A", "Elect Director Jane Roe", "FOR", "FOR"),
            _row("B", "Election of Directors: Jane Roe", "WITHHOLD", "AGAINST"),
            _row("C", "Jane Roe", "FOR", "FOR"),
            _row("A", "Report on lobbying", "FOR", "AGAINST", topic="governance", src="SECURITY HOLDER"),
            _row("B", "Shareholder proposal: report on lobbying activity", "AGAINST", "FOR", topic="governance", src=""),
            ]
    df = assign_items(pd.DataFrame(rows))
    assert df[df.topic == "director"]["item_id"].nunique() == 1
    df = add_source(df)
    b = df[(df.manager == "B") & (df.topic == "governance")].iloc[0]
    assert b["proposal_source"] == "shareholder"      # borrowed from manager A's label


def test_rec_field_semantics_detected_as_with_against_flag():
    """Field reads FOR when the manager voted with management, AGAINST when it did not (even on
    shareholder proposals): the detector must pick that reading and mark withholds as against-management."""
    rows = []
    for i in range(30):
        rows.append(dict(_row("A", f"d{i}", "FOR", "FOR"), proposal_source="management"))
    rows.append(dict(_row("A", "dw", "WITHHOLD", "AGAINST"), proposal_source="management"))
    for i in range(10):  # shareholder items voted AGAINST: with management, field says FOR
        rows.append(dict(_row("A", f"s{i}", "AGAINST", "FOR", topic="governance"), proposal_source="shareholder"))
    rows.append(dict(_row("A", "s_for", "FOR", "AGAINST", topic="governance"), proposal_source="shareholder"))
    df, sem = with_management_flag(pd.DataFrame(rows))
    assert sem.iloc[0]["field_semantics"] == "with/against flag"
    assert df.loc[df.description == "dw", "against_mgmt"].iloc[0] == 1
    assert df.loc[df.description == "s0", "against_mgmt"].iloc[0] == 0
    assert df.loc[df.description == "s_for", "against_mgmt"].iloc[0] == 1
