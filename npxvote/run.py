"""End to end: download (cached) -> parse -> analyze -> results/*.csv, results/*.png, results/summary.md."""
import json
from pathlib import Path

import pandas as pd

from . import analyze, charts, ingest

RES = Path(__file__).resolve().parent.parent / "results"


def main():
    RES.mkdir(exist_ok=True)
    print("1/5 download + parse N-PX filings (cached in data/raw)")
    for m, (sid, _) in ingest.MANAGERS.items():
        ingest.extract(m, sid)
    print("2/5 normalize + match items across managers")
    df, semantics = analyze.load_votes()
    meta = []
    for m, (sid, name) in ingest.MANAGERS.items():
        j = json.loads((ingest.sec.RAW / f"votes_{sid}.meta.json").read_text())
        j.update(fund=name, items_after_collapse=int((df.manager == m).sum()))
        meta.append(j)
    pd.DataFrame(meta).to_csv(RES / "filings_used.csv", index=False)
    semantics.to_csv(RES / "mgmt_rec_field_semantics.csv", index=False)
    df.drop(columns=["description"]).assign(description=df["description"].str[:300]).to_csv(
        RES / "ballot_items_all_managers.csv.gz", index=False)

    print("3/5 against-management rates + agreement")
    by_cat, overall = analyze.against_rates(df)
    by_cat.round(4).to_csv(RES / "against_mgmt_by_manager_category.csv", index=False)
    overall.round(4).to_csv(RES / "against_mgmt_by_manager.csv", index=False)
    lfl = analyze.like_for_like(df)
    lfl.round(4).to_csv(RES / "against_mgmt_like_for_like_vs_vanguard_ballots.csv", index=False)
    rate, n = analyze.rate_table(df)
    a_all, c_all = analyze.agreement(df)
    a_hard, c_hard = analyze.agreement(df, only_nontrivial=True)
    a_all.round(4).to_csv(RES / "agreement_matrix_all_items.csv")
    c_all.to_csv(RES / "agreement_matrix_all_items_n.csv")
    a_hard.round(4).to_csv(RES / "agreement_matrix_contested_items.csv")
    c_hard.to_csv(RES / "agreement_matrix_contested_items_n.csv")

    print("4/5 logistic model + contested items")
    metrics, per_mgr, d = analyze.fit_model(df)
    (RES / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    per_mgr.round(4).to_csv(RES / "model_by_manager_holdout.csv", index=False)
    items = analyze.contested(d)
    items.to_csv(RES / "contested_items.csv", index=False)
    items[items.needs_review].head(300).to_csv(RES / "contested_items_top300.csv", index=False)
    flags = (items.groupby("topic").apply(lambda g: pd.Series({
        "items": len(g), "split": (g["flag"].isin(["split", "split+surprise"])).mean(),
        "surprise": (g["flag"] == "surprise").mean()}), include_groups=False))
    flags.round(4).to_csv(RES / "review_share_by_topic.csv")

    print("5/5 charts + summary")
    charts.chart_rates(rate, n, RES / "against_rate_by_category.png")
    charts.chart_agreement(a_all, a_hard, c_hard, RES / "agreement_matrix.png")
    charts.chart_model(metrics, flags, RES / "model_and_review_queue.png")
    write_summary(df, overall, by_cat, metrics, items, semantics, lfl)


def write_summary(df, overall, by_cat, metrics, items, semantics, lfl):
    L = []
    L.append(f"items (manager x ballot item): {len(df):,}; unique ballot items: {df['item_id'].nunique():,}")
    L.append(f"items voted by 3+ managers: {len(items):,}; needing review: {int(items.needs_review.sum()):,} "
             f"({items.needs_review.mean():.1%}); routine: {(~items.needs_review).mean():.1%}")
    L.append(f"manager splits: {int(items.split.sum()):,} items; strong splits: {int(items.strong_split.sum()):,}")
    sop = by_cat[(by_cat.topic == "say_on_pay") & (by_cat.proposal_source == "management")].sort_values("rate")
    L.append("say-on-pay against-management rate: " + ", ".join(f"{r.manager} {r.rate:.1%} (n={r['items']})" for _, r in sop.iterrows()))
    dr = by_cat[(by_cat.topic == "director") & (by_cat.proposal_source == "management")].sort_values("rate")
    L.append("director against/withhold rate: " + ", ".join(f"{r.manager} {r.rate:.1%} (n={r['items']})" for _, r in dr.iterrows()))
    ls = lfl[(lfl.topic == "say_on_pay") & (lfl.proposal_source == "management")].sort_values("rate")
    L.append("say-on-pay against-mgmt, same ballots as Vanguard: " + ", ".join(f"{r.manager} {r.rate:.1%} (n={r['items']})" for _, r in ls.iterrows()))
    ld = lfl[(lfl.topic == "director") & (lfl.proposal_source == "management")].sort_values("rate")
    L.append("director against/withhold, same ballots as Vanguard: " + ", ".join(f"{r.manager} {r.rate:.1%} (n={r['items']})" for _, r in ld.iterrows()))
    sh = by_cat[by_cat.proposal_source == "shareholder"].groupby("manager").apply(
        lambda g: pd.Series({"n": g["items"].sum(), "rate": g["against"].sum() / g["items"].sum()}), include_groups=False)
    L.append("shareholder proposals supported (against mgmt): " + ", ".join(f"{m} {r.rate:.1%} (n={int(r.n)})" for m, r in sh.sort_values("rate").iterrows()))
    L.append("model: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}))
    (RES / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
