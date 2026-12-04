"""Against-management rates, agreement matrix, logistic model, contested items."""
import itertools

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

from . import ingest
from .match import assign_items
from .normalize import add_source, collapse, with_management_flag

MIN_MANAGERS = 3  # items need this many managers to count as "voted by several managers"


def load_votes():
    frames = []
    for m, (sid, _) in ingest.MANAGERS.items():
        frames.append(collapse(m, ingest.load_records(m, sid)))
    df = pd.concat(frames, ignore_index=True)
    df["proposal_source"] = None
    df = assign_items(df)   # item_id first: JPMorgan's blank voteSource is filled from other managers
    df = add_source(df)
    df, semantics = with_management_flag(df)
    return df, semantics


# ---------- against-management rates ----------
def against_rates(df):
    d = df.dropna(subset=["against_mgmt"]).copy()
    d["against_mgmt"] = d["against_mgmt"].astype(int)
    by_cat = (d.groupby(["manager", "topic", "proposal_source"])["against_mgmt"]
              .agg(items="size", against="sum", rate="mean").reset_index())
    overall = (d.groupby("manager")["against_mgmt"].agg(items="size", against="sum", rate="mean").reset_index())
    return by_cat, overall


def like_for_like(df, ref="Vanguard"):
    """Against-management rate on the SAME ballot items: only items that `ref` also voted (S&P 500 names).
    Removes the 'different holdings' confound (a micro-cap fund sees different ballots)."""
    ref_items = set(df.loc[df.manager == ref, "item_id"])
    d = df[df["item_id"].isin(ref_items)].dropna(subset=["against_mgmt"])
    return (d.groupby(["manager", "topic", "proposal_source"])["against_mgmt"]
            .agg(items="size", against="sum", rate="mean").reset_index())


def rate_table(df):
    """manager x topic against-management rate (mgmt + shareholder items together)."""
    d = df.dropna(subset=["against_mgmt"])
    t = d.pivot_table(index="manager", columns="topic", values="against_mgmt", aggfunc="mean")
    n = d.pivot_table(index="manager", columns="topic", values="against_mgmt", aggfunc="size")
    return t, n


# ---------- agreement ----------
def agreement(df, only_nontrivial=False):
    """Pairwise share of shared items where two managers cast the same stance."""
    shared = df.groupby("item_id")["manager"].transform("nunique") >= 2
    d = df[shared]
    if only_nontrivial:  # items where at least one manager cast something other than FOR/with management
        any_diff = d.groupby("item_id")["stance"].transform(lambda s: s.nunique() > 1)
        d = d[any_diff]
    wide = d.pivot(index="item_id", columns="manager", values="stance")
    mgrs = list(ingest.MANAGERS)
    agree = pd.DataFrame(np.nan, index=mgrs, columns=mgrs)
    count = pd.DataFrame(0, index=mgrs, columns=mgrs)
    for a, b in itertools.product(mgrs, mgrs):
        if a not in wide or b not in wide:
            continue
        if a == b:
            count.loc[a, b] = int(wide[a].notna().sum())
            agree.loc[a, b] = 1.0
            continue
        both = wide[[a, b]].dropna()
        count.loc[a, b] = len(both)
        if len(both):
            agree.loc[a, b] = (both[a] == both[b]).mean()
    return agree, count


# ---------- model ----------
def _design(df, enc=None):
    m, t, s = df["manager"].astype(str), df["topic"].astype(str), df["proposal_source"].astype(str)
    X = pd.DataFrame({"manager": m, "topic": t, "source": s,
                      "mgr_topic": m + "|" + t, "mgr_source": m + "|" + s, "topic_source": t + "|" + s})
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=1).fit(X)
    return enc.transform(X), enc


def fit_model(df, seed=0):
    d = df.dropna(subset=["against_mgmt"]).reset_index(drop=True)
    y = d["against_mgmt"].astype(int).to_numpy()
    groups = (d["cusip"] + "|" + d["meeting_date"]).to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(d, y, groups))
    Xtr, enc = _design(d.iloc[tr])
    Xte, _ = _design(d.iloc[te], enc)
    best_c, best_ll = 1.0, 9e9  # pick C by grouped CV on the training split only
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        ll = []
        for a, b in GroupKFold(n_splits=4).split(Xtr, y[tr], groups[tr]):
            pp = LogisticRegression(C=c, max_iter=2000).fit(Xtr[a], y[tr][a]).predict_proba(Xtr[b])[:, 1]
            ll.append(log_loss(y[tr][b], pp, labels=[0, 1]))
        if np.mean(ll) < best_ll:
            best_c, best_ll = c, float(np.mean(ll))
    clf = LogisticRegression(C=best_c, max_iter=2000).fit(Xtr, y[tr])
    p = clf.predict_proba(Xte)[:, 1]
    majority = int(y[tr].mean() >= 0.5)
    base_acc = accuracy_score(y[te], np.full(len(te), majority))
    base_p = np.full(len(te), y[tr].mean())
    # reference model without manager identity (topic + source only) to show what the manager adds
    ref_cols = ["topic", "source", "topic_source"]
    ref_enc = OneHotEncoder(handle_unknown="ignore").fit(
        pd.DataFrame({"topic": d.iloc[tr]["topic"], "source": d.iloc[tr]["proposal_source"],
                      "topic_source": d.iloc[tr]["topic"] + "|" + d.iloc[tr]["proposal_source"]}))
    mk = lambda x: ref_enc.transform(pd.DataFrame({"topic": x["topic"], "source": x["proposal_source"],
                                                   "topic_source": x["topic"] + "|" + x["proposal_source"]}))
    ref = LogisticRegression(C=1.0, max_iter=2000).fit(mk(d.iloc[tr]), y[tr])
    pr = ref.predict_proba(mk(d.iloc[te]))[:, 1]
    metrics = {
        "chosen_C": best_c, "n_train": int(len(tr)), "n_test": int(len(te)),
        "test_against_rate": float(y[te].mean()),
        "majority_baseline_accuracy": float(base_acc),
        "majority_baseline_auc": 0.5,
        "majority_baseline_logloss": float(log_loss(y[te], base_p)),
        "topic_source_only_accuracy": float(accuracy_score(y[te], pr >= 0.5)),
        "topic_source_only_auc": float(roc_auc_score(y[te], pr)),
        "topic_source_only_logloss": float(log_loss(y[te], pr)),
        "model_accuracy": float(accuracy_score(y[te], p >= 0.5)),
        "model_auc": float(roc_auc_score(y[te], p)),
        "model_logloss": float(log_loss(y[te], p)),
        "model_top_decile_capture": float(y[te][np.argsort(-p)[: max(1, len(p) // 10)]].sum() / max(y[te].sum(), 1)),
        "model_precision_at_0.5": float(((p >= 0.5) & (y[te] == 1)).sum() / max((p >= 0.5).sum(), 1)),
        "model_recall_at_0.5": float(((p >= 0.5) & (y[te] == 1)).sum() / max(y[te].sum(), 1)),
    }
    per = []
    te_df = d.iloc[te].assign(p=p)
    for m, g in te_df.groupby("manager"):
        yy = g["against_mgmt"].astype(int)
        per.append({"manager": m, "n_test": len(g), "against_rate": yy.mean(),
                    "baseline_acc": 1 - yy.mean() if yy.mean() < .5 else yy.mean(),
                    "model_acc": accuracy_score(yy, g["p"] >= .5),
                    "model_auc": roc_auc_score(yy, g["p"]) if yy.nunique() > 1 else np.nan})
    # out-of-fold predictions for every row (grouped 5-fold) -> used for "surprise" flags
    oof = np.zeros(len(d))
    for a, b in GroupKFold(n_splits=5).split(d, y, groups):
        Xa, enc = _design(d.iloc[a])
        Xb, _ = _design(d.iloc[b], enc)
        oof[b] = LogisticRegression(C=best_c, max_iter=2000).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
    d["p_against_oof"] = oof
    return metrics, pd.DataFrame(per), d


# ---------- contested items ----------
def contested(d, surprise_p=0.05):
    """d: rows with p_against_oof. Returns item-level table for items voted by >= MIN_MANAGERS managers."""
    d = d.copy()
    n = d.groupby("item_id")["manager"].transform("nunique")
    d = d[n >= MIN_MANAGERS]
    d["surprise"] = ((d["against_mgmt"] == 1) & (d["p_against_oof"] < surprise_p)) | \
                    ((d["against_mgmt"] == 0) & (d["p_against_oof"] > 0.5))
    rows = []
    for item, g in d.groupby("item_id"):
        st = g["stance"].value_counts()
        minority = int(st.iloc[1:].sum())
        split = len(st) > 1
        strong = split and minority >= max(2, int(np.ceil(0.25 * len(g))))
        sur = g[g["surprise"]]
        r0 = g.iloc[0]
        rows.append({
            "item_id": item, "issuer": r0["issuer"], "meeting_date": r0["meeting_date"],
            "topic": r0["topic"], "proposal_source": r0["proposal_source"],
            "description": r0["description"][:200], "n_managers": len(g),
            "votes": "; ".join(f"{m}={h}" for m, h in zip(g["manager"], g["how"])),
            "mgmt_position": "AGAINST" if r0["proposal_source"] == "shareholder" else "FOR",
            "split": split, "strong_split": strong, "minority_managers": minority,
            "surprise_managers": ", ".join(sur["manager"]), "n_surprise": len(sur),
            "flag": "split" if split and not len(sur) else ("surprise" if len(sur) and not split else
                    ("split+surprise" if split and len(sur) else "routine")),
        })
    out = pd.DataFrame(rows)
    out["minority_share"] = (out["minority_managers"] / out["n_managers"]).round(3)
    out["needs_review"] = out["flag"].ne("routine")
    out["wide"] = out["n_managers"] >= 6
    out = out.sort_values(["strong_split", "wide", "minority_share", "n_managers"], ascending=False)
    return out.drop(columns="wide").reset_index(drop=True)
