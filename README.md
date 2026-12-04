# npx-vote-consistency

Parses real SEC Form N-PX proxy voting records for 10 large fund managers, measures how often each votes against management, checks how often they agree on the same ballot item, and fits a small model that sorts ballot items into "routine" and "needs human review".

It is an independent side project built as a proxy for the problem [Pennant](https://getpennant.ai) works on. It is not affiliated with Pennant and uses public data only.

## What Pennant does

Pennant (YC S26, New York) sells AI proxy voting and governance intelligence to institutional investors. Its site calls it "The World Model for Corporate Governance". It turns a client's own voting guidelines into recommendations "with clear rationale and human review", tracks live filings and proposals, records comments, approvals and overrides, and exports N-PX filings for compliance. It says it "does not independently issue voting recommendations": the client's policy rules do. Sources: [getpennant.ai](https://getpennant.ai) and its YC company page.

## The problem

An institutional investor votes thousands of ballot items a season. Most are routine (elect the board, ratify the auditor). A few are nuanced and need a person. The hard part is the sorting: which items can be voted by policy, and which are contested enough that a human should look. Real peers disagree on a small slice of items, so that slice is where the review effort belongs.

N-PX is the public record of how funds actually voted. Since the 2024 rule change it is structured XML with standard vote categories, so it can show where large managers agree and where they split.

## What I built

A Python pipeline (`python -m npxvote.run`).

1. **Fetch.** EDGAR only. Generic User-Agent (`research-bot admin@example.com`), 6 requests per second, retries on 429/5xx. Each manager's filing is streamed and only that fund's records are kept (`data/raw/votes_<series>.jsonl.gz`). The filings are 25 to 400 MB of XML each; about 3 MB is kept in total. The cache is committed, so reruns work offline.
2. **Parse.** `npxvote/parse.py` streams the vote table with `iterparse`. Each record keeps issuer, CUSIP, meeting date, proposal text, N-PX categories, vote source (issuer or security holder), how voted, and the management recommendation field. It handles both namespace styles seen in real filings.
3. **Normalize.** Votes are normalized (FOR, AGAINST, WITHHOLD, ABSTAIN, frequency votes). Take-no-action lines are dropped. Multiple lines for one item, such as Vanguard's Investor Choice pass-through lines, are merged by share weight. Categories become 13 topics. Items are tagged as management or shareholder proposals.
4. **Match across managers.** The same ballot item is found by CUSIP, meeting date, topic, and either director surname or description similarity (Jaccard of 0.45 or more). That gives 25,241 unique ballot items; 8,449 were voted by three or more managers.
5. **Analyze.** Against-management rate by manager and category, a pairwise agreement matrix, a logistic regression, and a contested-items table.

Filings used, all N-PX for the year ended 30 June 2026 (filed Aug 2026), one fund per manager (`results/filings_used.csv`):

| Manager | Fund | Items (after merging lines) |
|---|---|---|
| Vanguard | 500 Index Fund | 6,596 |
| BlackRock | iShares Core S&P 500 ETF | 6,378 |
| State Street | SPDR Portfolio S&P 1500 Composite ETF | 14,542 |
| Fidelity | 500 Index Fund | 6,385 |
| T. Rowe Price | Growth Stock Fund | 774 |
| Capital Group | Growth Fund of America | 3,460 |
| JPMorgan | Large Cap Growth Fund | 955 |
| Dimensional | U.S. Core Equity 1 Portfolio | 22,403 |
| Invesco | S&P 500 Equal Weight ETF | 6,456 |
| Schwab | U.S. Large-Cap ETF | 8,796 |

76,745 manager-level ballot items in total.

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m npxvote.run    # about 10 seconds from the committed cache
.venv/bin/python -m pytest -q
./run.sh                           # both of the above
```

To redownload from EDGAR, delete `data/raw/votes_*`. The first run then streams about 600 MB and takes under a minute. Outputs go to `results/`.

## An important data finding: the "management recommendation" field

The N-PX field `managementRecommendation` is not what the name suggests for most filers. For 9 of 10 managers it reads FOR when the fund voted with management and AGAINST when it voted against, even on shareholder proposals (a shareholder proposal voted down shows FOR). JPMorgan's file shows the same pattern. I tested both readings per manager against a plain rule (management proposals: management wants FOR; shareholder proposals: management wants AGAINST). The with/against reading matched the rule on 99.8% to 100% of rows for every manager; the literal reading matched 85% to 95% (`results/mgmt_rec_field_semantics.csv`). So "against management" here is computed from that field with the with/against reading, and from the rule where the field is blank. If you took the field literally, directors would show about 0.1% against management when the true figure is 0.3% to 15%.

## Results

All numbers are from the 2025-26 voting year and these 10 funds.

### Against-management rate

Say-on-pay (management proposals only), all items each fund voted:

| Manager | Rate | Items |
|---|---|---|
| Vanguard | 1.6% | 501 |
| JPMorgan | 2.7% | 75 |
| Fidelity | 2.8% | 492 |
| BlackRock | 3.3% | 489 |
| State Street | 4.7% | 1,384 |
| T. Rowe Price | 5.6% | 54 |
| Schwab | 8.6% | 730 |
| Invesco | 10.1% | 495 |
| Capital Group | 20.2% | 238 |
| Dimensional | 21.1% | 2,204 |

Funds hold different companies, so I also compared on the same ballots (only items Vanguard also voted, which are mostly S&P 500 names). Dimensional voted against management on 14.8% of say-on-pay items (461) against Vanguard's 1.6% (501), and Capital Group on 15.4% (162). On director elections, same ballots, T. Rowe Price withheld or voted against 7.3% (427), Dimensional 5.9% (4,437), State Street 3.8%, and Vanguard 0.6% (4,829). Full tables: `against_mgmt_by_manager_category.csv` and `against_mgmt_like_for_like_vs_vanguard_ballots.csv`.

Shareholder proposals supported against management's wishes: BlackRock 5.2% (325 items), Vanguard 6.8%, Fidelity 9.8%, Dimensional 14.7%, State Street 15.6%, Invesco 29.4%, Capital Group 30.3% (208).

Chart: `results/against_rate_by_category.png`.

### Agreement matrix

Across all shared items the managers look alike: pairwise agreement runs from 86% to 98%. That is inflated by routine items everyone votes FOR. On only the items where managers did not all vote alike, it drops: Vanguard and JPMorgan 90%, Vanguard and Fidelity 87%, but Dimensional and State Street 22%, Dimensional and Capital Group 33%, Dimensional and Vanguard 48% (`results/agreement_matrix.png`, `agreement_matrix_*.csv`, with counts in the `_n` files). On contested items the managers are not interchangeable.

### Model

Logistic regression predicting "against management" from manager, category, proposal source (management or shareholder) and their interactions. Split by company meeting so the same meeting is never in both train and test: 57,541 train rows, 19,203 test rows, 6.8% positive.

| | Accuracy | AUC | Log loss |
|---|---|---|---|
| Majority baseline (always "with management") | 0.932 | 0.500 | 0.248 |
| Category + source only | 0.932 | 0.647 | 0.232 |
| Manager x category model | 0.935 | 0.794 | 0.207 |

Accuracy barely moves because 93% of votes are with management. AUC is the real signal: 0.79, against 0.65 when manager identity is left out, so who is voting matters as much as what is being voted. The top 10% of rows by score hold 31% of all against-management votes. At a 0.5 cutoff recall is only 7.6% (precision 68%), so it is a ranking tool, not a classifier. Per-manager AUC runs from 0.62 (BlackRock, Dimensional, State Street) to 0.90 (JPMorgan, Vanguard); see `model_by_manager_holdout.csv`.

### Contested items (the routine vs human-review split)

Among the 8,449 items voted by three or more managers, 7,218 (85.4%) are routine: all managers voted alike and no vote broke its manager's own pattern. The other 1,231 (14.6%) need review: 1,161 where managers split (229 are strong splits, where at least 25% and at least 2 managers voted the other way) and 70 where nobody split but one manager voted against its own predicted pattern (out-of-fold probability of the observed vote under 5%, or a with-management vote at over 50% probability of the opposite). By category, the review share is 0% for auditor ratification, 12% for directors, 22% for say-on-pay, 62% for governance and 90% for say-on-pay frequency. Full list: `results/contested_items.csv`.

Examples from `contested_items.csv`:
- **Palantir, shareholder proposal on political spending disclosure (2026-06-03):** 5 of 10 managers split. Invesco, T. Rowe Price, Capital Group, JPMorgan and State Street voted FOR; Vanguard, Fidelity, BlackRock, Schwab and Dimensional voted AGAINST.
- **Meta Platforms, director Peggy Alford (2026-05-27):** Fidelity, T. Rowe Price, Dimensional, State Street and Invesco withheld; the other five voted for.
- **AppLovin, say-on-pay (2026-06-03):** Capital Group, Invesco, Dimensional and State Street voted against; six voted for.

Charts: `results/model_and_review_queue.png`.

## Limits

- **One fund per manager, not the whole firm.** Vanguard's 500 Index Fund is not Vanguard's whole stewardship record, and active funds (T. Rowe, Capital, JPMorgan) hold few companies. Dimensional and State Street cover broad small-cap universes, so their raw rates are not comparable to the S&P 500 funds (hence the like-for-like table).
- **Index funds do not decide independently.** Several managers vote one policy across all their funds. Agreement here shows how their policies line up, not independent judgments.
- **Management's real recommendation is not in the data.** See the field finding above. "Against management" assumes management backs its own proposals and opposes shareholder ones. That is nearly always true but not always (a management-supported shareholder proposal would be misread).
- **ABSTAIN counts as against.** BlackRock logs some director votes as ABSTAIN; I count those as not supporting management.
- **Matching is heuristic.** Item wording differs by filer. A spot check of 8 random multi-manager clusters found them right, but near-duplicates within one meeting can merge (for example Twilio's equity plan and its employee stock purchase plan landed in one cluster). Director matching uses surname only.
- **JPMorgan leaves voteSource blank.** Its items borrow the label other managers gave the same item, then fall back to a with/against rule.
- **Multi-line items.** Where a filer reported split lines (Vanguard's Investor Choice), the stance carrying the most shares is the vote. Zero-share lines are ties and resolved by line count.
- **The model has no company features.** It cannot know why an item is contentious (a pay-for-performance miss, a board with no independent chair). "Surprise" flags only mean a vote was rare for that manager in that category. A real system would add issuer data.
- **The Dimensional file held exactly 500,000 records.** That is the filer's own count; I did not verify whether it is a filer-side cap.
- Not investment or voting advice. One filing season only.

## How it could plug into Pennant

- **Routine vs review baseline.** The 85/15 split gives a benchmark for how much of a ballot a policy engine should clear without a person.
- **Peer context on each flagged item.** Showing "6 of 10 large managers voted for, 4 against" next to a recommendation is cheap with this table and helps a reviewer.
- **Pattern-break alerts.** A client's own vote history can feed the same model to flag items that depart from its own pattern.
- **N-PX parsing.** Pennant exports N-PX; the same parser and the field-semantics check can validate incoming peer filings.

## Layout

```
npxvote/sec.py        EDGAR client: User-Agent, 6 req/s, retries, cache
npxvote/parse.py      N-PX XML parser (streaming)
npxvote/ingest.py     the 10 funds, stream + filter + cache
npxvote/normalize.py  vote and category normalization, field-semantics check
npxvote/match.py      cross-manager item matching
npxvote/analyze.py    rates, agreement, model, contested items
npxvote/charts.py     3 PNG charts
npxvote/run.py        pipeline
tests/                13 pytest tests on real and hand-built fixtures
results/              CSVs, PNGs, summary.txt
```
