import numpy as np
import pandas as pd

from npxvote import analyze, ingest


def _toy():
    mgrs = list(ingest.MANAGERS)[:3]
    rows = []
    for i in range(40):
        for m in mgrs:
            h = "FOR"
            if i % 10 == 0 and m == mgrs[0]:
                h = "AGAINST"            # one manager splits on 4 items
            rows.append(dict(manager=m, item_id=f"i{i}", stance=h, how=h, topic="say_on_pay" if i % 2 else "director",
                             proposal_source="management", against_mgmt=float(h != "FOR"), cusip=f"c{i}",
                             meeting_date="2026-01-01", issuer="Z", description="d"))
    return pd.DataFrame(rows), mgrs


def test_agreement_matrix():
    df, mgrs = _toy()
    a, n = analyze.agreement(df)
    assert a.loc[mgrs[1], mgrs[2]] == 1.0
    assert abs(a.loc[mgrs[0], mgrs[1]] - 36 / 40) < 1e-9
    assert n.loc[mgrs[0], mgrs[1]] == 40
    hard, _ = analyze.agreement(df, only_nontrivial=True)
    assert hard.loc[mgrs[0], mgrs[1]] == 0.0      # on contested items the dissenter always disagrees


def test_against_rates():
    df, mgrs = _toy()
    by_cat, overall = analyze.against_rates(df)
    r = overall.set_index("manager")["rate"]
    assert abs(r[mgrs[0]] - 4 / 40) < 1e-9 and r[mgrs[1]] == 0


def test_contested_flags_split_items():
    df, mgrs = _toy()
    df["p_against_oof"] = 0.5
    out = analyze.contested(df)
    assert out["split"].sum() == 4
    assert out.loc[out.split, "needs_review"].all()
