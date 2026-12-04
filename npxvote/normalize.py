"""Turn raw N-PX records into one clean row per (manager, ballot item)."""
import re
from collections import defaultdict
from datetime import datetime

import pandas as pd

# N-PX standard categories -> short topic labels. Order is priority when a record has several.
TOPIC_PRIORITY = [
    ("SECTION 14A SAY-ON-PAY VOTES", "say_on_pay"),
    ("DIRECTOR ELECTIONS", "director"),
    ("AUDIT-RELATED", "auditor"),
    ("ENVIRONMENT OR CLIMATE", "environment"),
    ("HUMAN RIGHTS OR HUMAN CAPITAL/WORKFORCE", "human_capital"),
    ("DIVERSITY, EQUITY, AND INCLUSION", "dei"),
    ("OTHER SOCIAL ISSUES", "social_other"),
    ("EXTRAORDINARY TRANSACTIONS", "m_and_a"),
    ("SHAREHOLDER RIGHTS AND DEFENSES", "rights_defenses"),
    ("CAPITAL STRUCTURE", "capital"),
    ("COMPENSATION", "comp_plan"),
    ("CORPORATE GOVERNANCE", "governance"),
]
SOCIAL = {"environment", "human_capital", "dei", "social_other"}
NO_VOTE = {"TAKENOACTION", "TAKENO ACTION", "DONOTVOTE", "NONE", "", "NOACTION", "NOVOTE"}
FREQ = {"ONEYEAR": "ONE YEAR", "1YEAR": "ONE YEAR", "1.0": "ONE YEAR", "1": "ONE YEAR",
        "TWOYEARS": "TWO YEARS", "2YEARS": "TWO YEARS", "2.0": "TWO YEARS", "2": "TWO YEARS",
        "THREEYEARS": "THREE YEARS", "3YEARS": "THREE YEARS", "3.0": "THREE YEARS", "3": "THREE YEARS"}


def norm_vote(s):
    """FOR / AGAINST / WITHHOLD / ABSTAIN / ONE|TWO|THREE YEARS / None (no vote or no recommendation)."""
    k = re.sub(r"[\s\-_]+", "", (s or "").upper())
    if k in NO_VOTE:
        return None
    if k in FREQ:
        return FREQ[k]
    if k in ("FOR", "AGAINST", "WITHHOLD", "ABSTAIN"):
        return k
    return "OTHER"


def stance(v):
    """Collapse WITHHOLD into AGAINST so director withholds compare with against votes."""
    return "AGAINST" if v == "WITHHOLD" else v


def norm_date(s):
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return datetime.strptime(s.strip(), fmt).date().isoformat()
        except (ValueError, AttributeError):
            pass
    return ""


def topic_of(categories):
    for raw, label in TOPIC_PRIORITY:
        if raw in categories:
            return label
    return "other"


def norm_desc(s):
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).split()


def record_key(r):
    cusip = (r["cusip"] or "").strip().upper()
    if not cusip and r.get("isin"):
        cusip = r["isin"][2:11].upper()
    return cusip


def collapse(manager, records):
    """One row per (cusip, meeting, description). Several lines for one item (e.g. Vanguard's
    Investor Choice pass-through votes, split votes) are merged: the stance carrying the most
    shares is the manager's vote; `mixed` marks items where lines disagreed."""
    groups = defaultdict(list)
    for r in records:
        groups[(record_key(r), norm_date(r["meeting_date"]), " ".join(norm_desc(r["description"])))].append(r)
    rows = []
    for (cusip, mdate, _), recs in groups.items():
        lines = []  # (stance, vote, rec, shares)
        for r in recs:
            for how, rec, sh in r["votes"]:
                v = norm_vote(how)
                if v is None:
                    continue
                lines.append((stance(v), v, norm_vote(rec), sh))
        if not lines:
            continue
        weight = defaultdict(float)
        count = defaultdict(int)
        for st, _, _, sh in lines:
            weight[st] += sh
            count[st] += 1
        best = max(weight, key=lambda k: (weight[k], count[k]))
        top = [ln for ln in lines if ln[0] == best]
        v = max({ln[1] for ln in top}, key=lambda x: sum(l[3] for l in top if l[1] == x))
        recs_top = [ln[2] for ln in top if ln[2] is not None]
        rec = max(set(recs_top), key=recs_top.count) if recs_top else None
        r0 = recs[0]
        cats = sorted({c for r in recs for c in r["categories"]})
        src = r0["vote_source"]
        rows.append({
            "manager": manager, "issuer": r0["issuer"], "cusip": cusip, "meeting_date": mdate,
            "description": r0["description"], "categories": "|".join(cats),
            "topic": topic_of(cats), "vote_source": src,
            "how": v, "stance": best, "mgmt_rec": rec,
            "shares": sum(l[3] for l in lines), "mixed": int(len(weight) > 1),
        })
    df = pd.DataFrame(rows)
    return df


SOCIAL_TOPICS = SOCIAL


def add_source(df):
    """management vs shareholder proposal, from N-PX voteSource (SECURITY HOLDER = shareholder).
    JPMorgan leaves voteSource blank, so for blank rows borrow the other managers' label for the same
    ballot item (needs item_id), and fall back to the topic (social/environmental items are shareholder-sponsored)."""
    s = df["vote_source"].str.upper()
    known = s.ne("")
    src = pd.Series(pd.NA, index=df.index, dtype="object")
    src[known] = s[known].str.contains("SECURITY").map({True: "shareholder", False: "management"})
    if "item_id" in df:
        item_src = (pd.DataFrame({"i": df["item_id"], "s": src}).dropna()
                    .groupby("i")["s"].agg(lambda x: x.value_counts().index[0]))
        src = src.fillna(df["item_id"].map(item_src))
    # Still blank (item only JPMorgan voted): on the with/against reading of the rec field that the
    # other nine managers use, a management item has rec == how and a shareholder item has rec != how.
    mism = (df["how"].isin(["FOR", "AGAINST"]) & df["mgmt_rec"].isin(["FOR", "AGAINST"])
            & ~df["topic"].isin(["director", "auditor", "say_on_pay", "sop_frequency"]))
    src = src.fillna((mism & df["how"].ne(df["mgmt_rec"])).map({True: "shareholder", False: pd.NA}))
    src = src.fillna(df["topic"].isin(SOCIAL_TOPICS).map({True: "shareholder", False: "management"}))
    df["proposal_source"] = src
    return df


def with_management_flag(df):
    """Decide per manager what the N-PX `managementRecommendation` field actually holds, then build
    `against_mgmt`.

    On real filings, 9 of 10 managers write FOR when the fund voted WITH management and AGAINST when it
    voted against (a with/against flag, even for shareholder proposals), while JPMorgan writes the
    true recommendation. Rather than assume, test both readings against a plain rule (management
    proposals -> management wants FOR; shareholder proposals -> management wants AGAINST) and keep the
    reading that agrees more with the rule. Returns (df, semantics table)."""
    rule_pos = df["proposal_source"].map({"management": "FOR", "shareholder": "AGAINST"})
    rule_am = df["stance"].ne(rule_pos)
    ok = df["mgmt_rec"].notna() & ~df["topic"].eq("sop_frequency")
    df["against_mgmt"] = float("nan")
    rows = []
    for m, g in df.groupby("manager"):
        idx = g.index[ok[g.index]]
        flag_am = df.loc[idx, "mgmt_rec"].eq("AGAINST")
        true_am = df.loc[idx, "mgmt_rec"].map(stance).ne(df.loc[idx, "stance"])
        a_flag = float((flag_am == rule_am[idx]).mean())
        a_true = float((true_am == rule_am[idx]).mean())
        sem = "with/against flag" if a_flag >= a_true else "true recommendation"
        am = flag_am if a_flag >= a_true else true_am
        has = g.index[df.loc[g.index, "mgmt_rec"].notna()]
        flag = df.loc[has, "mgmt_rec"].eq("AGAINST") if a_flag >= a_true else \
            df.loc[has, "mgmt_rec"].map(stance).ne(df.loc[has, "stance"])
        df.loc[has, "against_mgmt"] = flag.astype(float)
        miss = g.index[df.loc[g.index, "mgmt_rec"].isna() & ~df.loc[g.index, "topic"].eq("sop_frequency")]
        df.loc[miss, "against_mgmt"] = rule_am[miss].astype(float)  # no usable field: plain rule
        rows.append({"manager": m, "field_semantics": sem, "agree_if_flag": round(a_flag, 4),
                     "agree_if_true_rec": round(a_true, 4), "rows_missing_rec": int(len(miss))})
    return df, pd.DataFrame(rows)
