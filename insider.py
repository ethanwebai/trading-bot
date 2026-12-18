"""Insider cluster-buying detector using free SEC EDGAR data (Form 4 open-market purchases).
Research notes baked in: only code 'P' (real open-market buys) count; 10b5-1 pre-planned trades are dropped;
clusters (2+ insiders) or a large single officer buy are required; stale filings are ignored because most of
the edge is captured before/at disclosure."""
import os, time, datetime as dt
import xml.etree.ElementTree as ET
import requests

UA = os.getenv("SEC_USER_AGENT", "trading-scanner personal-use alvinpan4@gmail.com")
HEAD = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}


def _get(url):
    time.sleep(0.12)          # stay well under SEC's 10 requests/second limit
    r = requests.get(url, headers=HEAD, timeout=30)
    r.raise_for_status()
    return r


def cik_map():
    j = _get("https://www.sec.gov/files/company_tickers.json").json()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in j.values()}


def recent_form4(cik, since_iso):
    j = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    rec = j.get("filings", {}).get("recent", {})
    out = []
    for form, fdate, acc, doc in zip(rec.get("form", []), rec.get("filingDate", []),
                                     rec.get("accessionNumber", []), rec.get("primaryDocument", [])):
        if form == "4" and fdate >= since_iso:
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc.split('/')[-1]}"
            out.append((fdate, url))
    return out


def _txt(node, path):
    x = node.find(path)
    return x.text.strip() if x is not None and x.text else None


def parse_form4(xml_text):
    """Returns list of open-market purchase dicts from one Form 4 XML."""
    root = ET.fromstring(xml_text)
    if (_txt(root, "aff10b5One") or "0").lower() in ("1", "true"):
        return []
    owner_node = root.find("reportingOwner")
    if owner_node is None:
        return []
    name = (_txt(owner_node, "reportingOwnerId/rptOwnerName") or "?").upper()
    rel = owner_node.find("reportingOwnerRelationship")
    officer = bool(rel is not None and ((_txt(rel, "isOfficer") or "0").lower() in ("1", "true")))
    director = bool(rel is not None and ((_txt(rel, "isDirector") or "0").lower() in ("1", "true")))
    out = []
    for t in root.findall(".//nonDerivativeTransaction"):
        if _txt(t, "transactionCoding/transactionCode") != "P":
            continue
        if _txt(t, "transactionAmounts/transactionAcquiredDisposedCode/value") not in (None, "A"):
            continue
        try:
            sh = float(_txt(t, "transactionAmounts/transactionShares/value"))
            px = float(_txt(t, "transactionAmounts/transactionPricePerShare/value"))
            day = _txt(t, "transactionDate/value")[:10]
        except (TypeError, ValueError):
            continue
        if px > 0 and sh > 0:
            out.append(dict(owner=name, officer=officer, director=director, date=day, value=sh * px))
    return out


def summarize(trades, filing_dates, today, min_total=50_000, solo_min=150_000, max_filing_age=4):
    """Apply the cluster rules to one company's recent purchases. Returns dict or None."""
    if not trades:
        return None
    owners = {t["owner"] for t in trades}
    total = sum(t["value"] for t in trades)
    insider_role = any(t["officer"] for t in trades)
    cluster = len(owners) >= 2 and total >= min_total
    solo = len(owners) == 1 and insider_role and total >= solo_min
    if not (cluster or solo):
        return None
    latest = max(filing_dates)
    if (today - dt.date.fromisoformat(latest)).days > max_filing_age:
        return None            # signal is stale; most of the edge is already gone
    return dict(n_owners=len(owners), total=total, officer=insider_role, latest=latest,
                first_trade=min(t["date"] for t in trades))


def scan(tickers, today=None, lookback_days=14):
    today = today or dt.date.today()
    since = (today - dt.timedelta(days=lookback_days)).isoformat()
    try:
        cmap = cik_map()
    except Exception as e:
        print("SEC ticker map failed:", e); return {}
    found = {}
    for t in tickers:
        cik = cmap.get(t)
        if not cik:
            continue
        try:
            filings = recent_form4(cik, since)
            trades, fdates = [], []
            for fdate, url in filings[:25]:
                try:
                    p = parse_form4(_get(url).text)
                except Exception:
                    continue
                if p:
                    trades += p; fdates.append(fdate)
            res = summarize(trades, fdates, today)
            if res:
                found[t] = res
        except Exception:
            continue
    return found
