"""Match the same ballot item across managers' filings (descriptions are free text and differ)."""
import re
from collections import defaultdict

import pandas as pd

from .normalize import norm_desc

STOP = set("the of and to a an for in on by be as is that this our with or at from its are will shall vote proposal "
           "company inc corp corporation shareholder shareholders stockholder stockholders".split())
TITLES = {"jr", "sr", "ii", "iii", "iv", "dr", "mr", "ms", "mrs", "phd", "md", "cpa"}
FREQ_RE = re.compile(r"frequen|how often|every (?:one|1|two|2|three|3) year", re.I)


def director_key(desc):
    d = re.sub(r"\([^)]*\)", " ", desc or "")
    d = d.split(":")[-1]
    toks = [t for t in re.sub(r"[^a-z\- ]+", " ", d.lower()).split() if t not in TITLES]
    return toks[-1] if toks else ""


def tokens(desc):
    return {t for t in norm_desc(desc) if t not in STOP and len(t) > 2}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def assign_items(df, thresh=0.45):
    """Add item_id: same company meeting + same topic + same director surname / similar wording."""
    df = df.copy()
    is_freq = df["topic"].eq("say_on_pay") & df["description"].str.contains(FREQ_RE)
    df.loc[is_freq, "topic"] = "sop_frequency"
    df["item_id"] = ""
    ids = {}
    for (cusip, mdate, topic), g in df.groupby(["cusip", "meeting_date", "topic"], sort=False):
        base = f"{cusip}|{mdate}|{topic}"
        if topic == "director":
            keys = g["description"].map(director_key)
        elif topic in ("say_on_pay", "auditor", "sop_frequency"):
            keys = pd.Series("", index=g.index)
        else:
            reps = []  # cluster representatives (token sets)
            out = []
            for d in g["description"]:
                t = tokens(d)
                for i, rep in enumerate(reps):
                    if jaccard(t, rep) >= thresh:
                        out.append(str(i))
                        break
                else:
                    reps.append(t)
                    out.append(str(len(reps) - 1))
            keys = pd.Series(out, index=g.index)
        df.loc[g.index, "item_id"] = base + "|" + keys
    # one row per manager per item (keep the largest position)
    df = df.sort_values("shares", ascending=False).drop_duplicates(["manager", "item_id"])
    return df.reset_index(drop=True)
