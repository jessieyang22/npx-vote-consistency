"""Parsers for N-PX XML: the cover page (primary_doc.xml) and the vote table (proxy table XML)."""
import re
import xml.etree.ElementTree as ET


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def parse_cover(xml_bytes):
    """Return dict(series_id, series_name, period, report_type) for a one-series N-PX filing."""
    text = xml_bytes.decode("utf-8", "replace")
    out = {"series_id": None, "series_name": None, "period": None, "report_type": None}
    m = re.search(r"<idOfSeries>([^<]+)</idOfSeries>\s*<nameOfSeries>([^<]+)</nameOfSeries>", text)
    if m:
        out["series_id"], out["series_name"] = m.group(1).strip(), m.group(2).strip()
    else:
        m = re.search(r"<seriesId>([^<]+)</seriesId>\s*<!--Field: Pseudo-Tag; ID: Series Name; Data: ([^>]*?)-->", text)
        if m:
            out["series_id"], out["series_name"] = m.group(1).strip(), m.group(2).strip()
    m = re.search(r"<periodOfReport>([^<]+)</periodOfReport>", text)
    out["period"] = m.group(1) if m else None
    m = re.search(r"<reportType>([^<]+)</reportType>", text)
    out["report_type"] = m.group(1) if m else None
    return out


def _text(el, name):
    c = el.find(f"{{*}}{name}")
    return c.text.strip() if c is not None and c.text else ""


def iter_votes(source):
    """Yield one dict per proxyTable record (a ballot item, with how the fund voted).

    `source` is a path or file object. Parsed with iterparse so 25 MB files stay cheap.
    A record can carry several vote lines (split votes) and several categories; both are kept.
    """
    for _, el in ET.iterparse(source, events=("end",)):
        if _local(el.tag) != "proxyTable":
            continue
        cats = [_text(c, "categoryType") for c in el.findall(".//{*}voteCategory")]
        votes = []
        for vr in el.findall(".//{*}voteRecord"):
            try:
                shares = float(_text(vr, "sharesVoted") or 0)
            except ValueError:
                shares = 0.0
            votes.append((_text(vr, "howVoted"), _text(vr, "managementRecommendation"), shares))
        try:
            total = float(_text(el, "sharesVoted") or 0)
        except ValueError:
            total = 0.0
        yield {
            "issuer": _text(el, "issuerName"),
            "cusip": _text(el, "cusip"),
            "isin": _text(el, "isin"),
            "meeting_date": _text(el, "meetingDate"),
            "description": _text(el, "voteDescription"),
            "categories": cats,
            "vote_source": _text(el, "voteSource"),
            "shares_voted": total,
            "votes": votes,
            "series": _text(el, "voteSeries"),
        }
        el.clear()
