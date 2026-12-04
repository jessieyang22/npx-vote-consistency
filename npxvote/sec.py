"""Minimal polite EDGAR client: generic User-Agent, <= 6 requests/second, disk cache."""
import json
import re
import time
from pathlib import Path

import requests

USER_AGENT = "research-bot admin@example.com"
MIN_INTERVAL = 1 / 6  # stay under SEC's 10 req/s, and under the 8 req/s cap for this project
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

_last = [0.0]
_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})


def _throttle():
    wait = MIN_INTERVAL - (time.monotonic() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.monotonic()


def get(url, retries=4, stream=False):
    for attempt in range(retries):
        _throttle()
        r = _session.get(url, timeout=120, stream=stream)
        if r.status_code == 200:
            return r
        if r.status_code in (429, 503, 500):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
    r.raise_for_status()


def cached_json(url, name):
    p = RAW / name
    if p.exists():
        return json.loads(p.read_text())
    data = get(url).json()
    p.write_text(json.dumps(data))
    return data


def cached_file(url, name):
    """Download url to data/raw/name once (streamed). Returns the Path."""
    p = RAW / name
    if p.exists() and p.stat().st_size > 0:
        return p
    tmp = p.with_suffix(p.suffix + ".part")
    with get(url, stream=True) as r, open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.rename(p)
    return p


def submissions(cik):
    """All N-PX filings (recent + older pages) for a CIK as dicts."""
    cik10 = f"{int(cik):010d}"
    d = cached_json(f"https://data.sec.gov/submissions/CIK{cik10}.json", f"sub_{cik10}.json")
    blocks = [d["filings"]["recent"]]
    for f in d["filings"].get("files", []):
        blocks.append(cached_json(f"https://data.sec.gov/submissions/{f['name']}", f"sub_{f['name']}"))
    out = []
    for b in blocks:
        for i, form in enumerate(b["form"]):
            if form == "N-PX":
                out.append({"acc": b["accessionNumber"][i], "filed": b["filingDate"][i], "cik": int(cik)})
    return sorted(out, key=lambda x: x["filed"], reverse=True)


def folder_url(cik, acc):
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"


def filing_files(cik, acc):
    d = cached_json(folder_url(cik, acc) + "/index.json", f"idx_{acc}.json")
    return {i["name"]: i for i in d["directory"]["item"]}


def series_filings(series_id):
    """N-PX filings (newest first) that list a fund series, via the EDGAR browse feed (cached)."""
    p = RAW / f"atom_{series_id}.xml"
    if not p.exists():
        url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=" + series_id +
               "&type=N-PX&dateb=&owner=include&count=40&output=atom")
        p.write_bytes(get(url).content)
    text = p.read_text("utf-8", "replace")
    out = []
    for e in re.findall(r"<content type=\"text/xml\">(.*?)</content>", text, re.S):
        g = lambda t: (re.search(rf"<{t}>([^<]*)</{t}>", e) or [None, ""])[1]
        href = g("filing-href")
        m = re.search(r"/data/(\d+)/(\d{18})/", href)
        acc = g("accession-number")
        out.append({"acc": acc, "filed": g("filing-date"), "type": g("filing-type"),
                    "cik": int(m.group(1)) if m else None})
    return sorted(out, key=lambda x: x["filed"], reverse=True)
