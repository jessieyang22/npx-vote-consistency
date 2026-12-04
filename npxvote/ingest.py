"""Pick one representative fund per manager, stream its N-PX vote table, cache a compact extract."""
import gzip
import json
import sys
import xml.etree.ElementTree as ET

from . import sec
from .parse import iter_votes

# One representative registrant series per manager. Chosen for (a) being a large, well known fund,
# (b) holding mostly US large caps so ballots overlap across managers, (c) a mix of index and active.
MANAGERS = {
    "Vanguard": ("S000002839", "Vanguard 500 Index Fund"),
    "BlackRock": ("S000004310", "iShares Core S&P 500 ETF"),
    "State Street": ("S000006973", "SPDR Portfolio S&P 1500 Composite ETF"),
    "Fidelity": ("S000006027", "Fidelity 500 Index Fund"),
    "T. Rowe Price": ("S000002087", "T. Rowe Price Growth Stock Fund"),
    "Capital Group": ("S000009228", "Growth Fund of America"),
    "JPMorgan": ("S000003856", "JPMorgan Large Cap Growth Fund"),
    "Dimensional": ("S000000979", "DFA U.S. Core Equity 1 Portfolio"),
    "Invesco": ("S000060812", "Invesco S&P 500 Equal Weight ETF"),
    "Schwab": ("S000026632", "Schwab U.S. Large-Cap ETF"),
}
SEASON_START = "2026-07-01"  # filing season covering July 2025 - June 2026


def _data_file(cik, acc):
    files = sec.filing_files(cik, acc)
    xmls = [n for n in files if n.lower().endswith(".xml") and n != "primary_doc.xml"]
    xmls.sort(key=lambda n: -int(files[n]["size"] or 0))
    return xmls[0] if xmls else None


def extract(manager, series_id, verbose=True):
    """Stream the filing's vote table; keep only records for `series_id`. Returns the cache path."""
    out = sec.RAW / f"votes_{series_id}.jsonl.gz"
    meta = sec.RAW / f"votes_{series_id}.meta.json"
    if out.exists() and meta.exists():
        return out
    cands = [f for f in sec.series_filings(series_id) if f["filed"] >= SEASON_START]
    cands.sort(key=lambda f: (f["type"] != "N-PX", f["filed"]))  # originals first
    for f in cands:
        name = _data_file(f["cik"], f["acc"])
        if not name:
            continue
        url = sec.folder_url(f["cik"], f["acc"]) + "/" + name
        if verbose:
            print(f"  {manager}: streaming {f['acc']} ({f['type']}, {f['filed']}) {name}", flush=True)
        n = kept = 0
        tmp = out.with_suffix(".tmp")
        with sec.get(url, stream=True) as r, gzip.open(tmp, "wt") as g:
            r.raw.decode_content = True
            for rec in iter_votes(r.raw):
                n += 1
                if rec["series"] == series_id:
                    g.write(json.dumps(rec) + "\n")
                    kept += 1
        if kept == 0:
            tmp.unlink()
            continue
        tmp.rename(out)
        meta.write_text(json.dumps({"manager": manager, "series_id": series_id, "accession": f["acc"],
                                    "filed": f["filed"], "form": f["type"], "file": name,
                                    "records_in_file": n, "records_kept": kept}))
        if verbose:
            print(f"  {manager}: kept {kept:,} of {n:,} records", flush=True)
        return out
    raise RuntimeError(f"no usable {SEASON_START}+ N-PX data for {manager} {series_id}")


def load_records(manager, series_id):
    p = extract(manager, series_id)
    with gzip.open(p, "rt") as g:
        for line in g:
            yield json.loads(line)


if __name__ == "__main__":
    only = sys.argv[1:]
    for m, (sid, _) in MANAGERS.items():
        if only and m not in only:
            continue
        extract(m, sid)
