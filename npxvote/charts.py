"""Three PNG charts (matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, GREY, RED = "#1f3a5f", "#2a9d8f", "#9aa5b1", "#c0392b"
TOPIC_ORDER = ["director", "say_on_pay", "auditor", "comp_plan", "governance", "capital", "rights_defenses",
               "m_and_a", "environment", "human_capital", "dei", "social_other"]


def heatmap(ax, data, rows, cols, fmt, cmap, vmin=None, vmax=None, mask=None):
    arr = np.ma.masked_invalid(np.where(mask, np.nan, data) if mask is not None else data)
    im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = arr[i, j]
            if not np.ma.is_masked(v):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7,
                        color="white" if (v - (vmin or 0)) / ((vmax or np.nanmax(arr)) - (vmin or 0) + 1e-9) > .6 else "black")
    return im


def chart_rates(rate, n, path, min_n=15):
    cols = [c for c in TOPIC_ORDER if c in rate.columns]
    rate, n = rate[cols], n[cols]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    im = heatmap(ax, rate.to_numpy() * 100, list(rate.index), cols, lambda v: f"{v:.0f}", "Blues", 0, 100,
                 mask=(n.fillna(0).to_numpy() < min_n))
    ax.set_title("Against-management rate (%%) by manager and category\n(blank = fewer than %d items)" % min_n, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=.8, label="% of items voted against management")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_agreement(a_all, a_hard, n_hard, path):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"wspace": 0.35})
    for ax, a, t in ((axs[0], a_all, "All shared ballot items"),
                     (axs[1], a_hard, "Only items where managers did not all vote alike")):
        im = heatmap(ax, a.to_numpy() * 100, list(a.index), list(a.columns), lambda v: f"{v:.0f}", "YlGnBu", 0, 100)
        ax.set_title(t, fontsize=10)
    fig.suptitle("Pairwise agreement (% of shared items with the same vote)", fontsize=12)
    fig.colorbar(im, ax=axs, shrink=.8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def chart_model(metrics, flags, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axs[0]
    labels = ["Accuracy", "AUC"]
    series = [("Majority baseline", [metrics["majority_baseline_accuracy"], 0.5], GREY),
              ("Category + source only", [metrics["topic_source_only_accuracy"], metrics["topic_source_only_auc"]], TEAL),
              ("Manager x category model", [metrics["model_accuracy"], metrics["model_auc"]], NAVY)]
    w = .25
    for k, (name, vals, col) in enumerate(series):
        b = ax.bar(np.arange(2) + (k - 1) * w, vals, w, label=name, color=col)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + .01, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(2), labels)
    ax.set_ylim(0, 1.3)
    ax.set_title("Holdout: predicting 'against management'\n(%s test rows, %.1f%% positive)" %
                 (f"{metrics['n_test']:,}", metrics["test_against_rate"] * 100), fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[1]
    f = flags.copy()
    f = f.loc[[t for t in TOPIC_ORDER + ["sop_frequency"] if t in f.index]]
    left = np.zeros(len(f))
    for col, c, lab in (("split", RED, "managers split"), ("surprise", "#e9a23b", "vote off a manager's pattern only")):
        ax.barh(f.index, f[col] * 100, left=left, color=c, label=lab)
        left += f[col].to_numpy() * 100
    for i, (t, tot) in enumerate(zip(f.index, left)):
        ax.text(tot + .5, i, f"{tot:.0f}%  (n={int(f.loc[t, 'items'])})", va="center", fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("% of items voted by 3+ managers that need human review")
    ax.set_title("Where the review queue comes from", fontsize=10)
    ax.legend(fontsize=7, loc="center right")
    ax.set_xlim(0, max(left) * 1.45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
