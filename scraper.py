import csv
import os
import re
import time
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# Prevent locale-related crashes in some Conda/Python subprocess setups.
os.environ.setdefault("LC_ALL", "en_US.UTF-8")
os.environ.setdefault("LANG", "en_US.UTF-8")

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept-Language": "en-US,en;q=0.9",
}

TICKERS = [
    "RY", "TD", "BNS", "ENB", "SU",
    "CNQ", "CP", "BCE", "T", "AC",
    "SHOP", "NTR", "TRP", "POW",
    "ATD", "IFC", "WCN", "GIB.A",
    "CSU", "FTS",
]

# Short tickers (e.g. RY) match unrelated symbols in search/URLs (RYN, Ryder). Prefer a
# company name for DuckDuckGo queries; falls back to the ticker if missing.
TICKER_SEARCH_NAMES = {
    "RY": "Royal Bank of Canada",
    "TD": "The Toronto-Dominion Bank",
    "BNS": "Bank of Nova Scotia",
    "ENB": "Enbridge",
    "SU": "Suncor Energy",
    "CNQ": "Canadian Natural Resources",
    "CP": "Canadian Pacific Kansas City",
    "BCE": "BCE",
    "T": "TELUS",
    "AC": "Air Canada",
    "SHOP": "Shopify",
    "NTR": "Nutrien",
    "TRP": "TC Energy",
    "POW": "Power Corporation of Canada",
    "ATD": "Alimentation Couche-Tard",
    "IFC": "Intact Financial",
    "WCN": "Waste Connections",
    "GIB.A": "CGI Inc",
    "CSU": "Constellation Software",
    "FTS": "Fortis",
}

# How many calendar quarters to try to fetch (past ~2 years = 8 quarters).
QUARTERS_TO_FETCH = int(os.getenv("QUARTERS_TO_FETCH", "8"))
# Step back this many quarters from "today" before building the window. Default 1 skips the
# current calendar quarter (often not reported yet), which is the usual reason for 7/8 hits.
QUARTER_SKIP = int(os.getenv("QUARTER_SKIP", "1"))

ALLOWED_DOMAINS = (
    "fool.com",
    "investing.com",
    "marketscreener.com",
    "finance.yahoo.com",
    "insidermonkey.com",
)

def _listing_symbol_for_search(ticker):
    """Symbols used in (NYSE:…) / (TSX:…) snippets differ from TSX dot tickers."""
    u = ticker.upper()
    if u == "GIB.A":
        return "GIB"
    return ticker


CUTOFF_DATE = datetime.now() - timedelta(days=730)
MAX_RESULTS_PER_QUERY = int(os.getenv("MAX_RESULTS_PER_QUERY", "40"))
MAX_LINKS_PER_TICKER = int(os.getenv("MAX_LINKS_PER_TICKER", "40"))
REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "1.0"))


def search_links(query):
    """
    Return (url, title) pairs. Prefer the `ddgs` package; the legacy DDG HTML endpoint
    often returns a bot challenge with no `a.result__a` results.
    """
    out = []
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            for row in ddgs.text(query, max_results=MAX_RESULTS_PER_QUERY):
                href = row.get("href") or row.get("url") or ""
                title = row.get("title") or ""
                if href and href.startswith("http"):
                    out.append((href, title))
        if out:
            return out
    except ImportError:
        pass
    except Exception:
        pass

    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException:
        return []

    soup = BeautifulSoup(r.text, "lxml")
    for a in soup.select("a.result__a"):
        href = a.get("href", "")
        if not href:
            continue
        if "duckduckgo.com/l/?" in href:
            m = re.search(r"[?&]uddg=([^&]+)", href)
            if m:
                href = requests.utils.unquote(m.group(1))
        if href.startswith("http"):
            out.append((href, ""))
    return out[:MAX_RESULTS_PER_QUERY]


def url_matches_ticker_intent(url, ticker):
    """Reject obvious wrong-company URLs (e.g. TD SYNNEX vs TD Bank slug patterns)."""
    u = url.lower()
    tk = ticker.upper().replace(".", "")
    if tk == "TD" and ("synnex" in u or "td-synnex" in u or "-snx-" in u):
        return False
    if tk == "RY" and ("rayonier" in u or "royal-gold" in u or "ryn-" in u):
        return False
    return True


def title_is_target_company(title, ticker):
    """
    Search hits often include the wrong issuer (e.g. 'TD' matches 'TD SYNNEX (SNX)').
    Require title to name the intended company or the correct exchange ticker.
    """
    if not title:
        return False
    raw = title.strip()
    t = raw.lower()
    compact = re.sub(r"\s+", "", t)
    tk = ticker.upper().replace(".", "")

    if tk == "TD":
        if "synnex" in t:
            return False
        if re.search(r"\(snx\)", t) and "toronto" not in t:
            return False
        return bool(
            re.search(r"\((?:nyse|tsx):td\)", compact)
            or ("toronto" in t and "dominion" in t)
        )

    if tk == "RY":
        if any(bad in t for bad in ("synnex", "rayonier", "royal gold", "ryan specialty")):
            return False
        return bool(
            re.search(r"\((?:nyse|tsx):ry\)", compact)
            or "royal bank of canada" in t
        )

    if tk == "T":
        return bool(re.search(r"\((?:nyse|tsx):t\)", compact) or "telus" in t)

    if tk == "AC":
        return bool(
            re.search(r"\((?:nyse|nasdaq|tsx):ac\)", compact)
            or "air canada" in t
        )

    if tk == "GIB.A":
        return bool(
            re.search(r"\((?:nyse|tsx):gib\)", compact)
            or ("cgi" in t and ("inc" in t or "group" in t))
        )

    if re.search(rf"\((?:nyse|nasdaq|tsx|tsx-v|cve|otc):{re.escape(tk.lower())}\)", compact):
        return True
    name = TICKER_SEARCH_NAMES.get(ticker, "")
    if name and name.lower() in t:
        return True
    return False


def _ticker_matches_url_or_context(url, ticker, search_title):
    """
    Avoid substring false positives (e.g. ticker RY matching ...-ryn-... or Rayonier).
    """
    t = ticker.lower().replace(".", "")
    u = url.lower()
    if re.search(rf"(^|[-_/]){re.escape(t)}([-_/.?#]|$)", u):
        return True
    blob = f"{u} {(search_title or '').lower()}"
    if re.search(rf"\b{re.escape(t)}\b", blob):
        return True
    compact = re.sub(r"\s+", "", blob)
    if re.search(rf"\((?:nyse|nasdaq|tsx):{re.escape(t)}\)", compact):
        return True
    return False


def _slug_quarter_year(href, ticker):
    """
    Extract (calendar_year, quarter) from known transcript URL patterns when possible.
    DDG titles can say the wrong year while the URL slug is authoritative (especially on Fool).
    """
    u = (href or "").lower()
    tk = ticker.lower().replace(".", "")

    m = re.search(rf"-{re.escape(tk)}-q([1-4])-(20\d{{2}})", u)
    if m:
        return int(m.group(2)), int(m.group(1))

    if ticker.upper() == "GIB.A":
        m = re.search(r"-gib-q([1-4])-(20\d{2})", u)
        if m:
            return int(m.group(2)), int(m.group(1))

    m = re.search(rf"q([1-4])-(20\d{{2}})(?:-|[\"']|/|$)", u)
    if m:
        return int(m.group(2)), int(m.group(1))

    m = re.search(rf"[/-]q([1-4])[/-](20\d{{2}})\b", u)
    if m:
        return int(m.group(2)), int(m.group(1))

    m = re.search(r"[_]q([1-4])[_](20\d{2})\b", u)
    if m:
        return int(m.group(2)), int(m.group(1))

    return None


def result_matches_quarter_target(href, search_title, target_year, target_quarter, ticker):
    """
    Search engines often return older transcripts for the same company. Require the hit
    to match the requested fiscal quarter/year. Prefer the URL slug over the snippet title
    when the slug encodes Q/Y (Fool/InsiderMonkey are reliable).
    """
    slug_qy = _slug_quarter_year(href, ticker)
    if slug_qy is not None:
        y, q = slug_qy
        return (y, q) == (target_year, target_quarter)

    t = search_title or ""
    if re.search(rf"Q\s*{target_quarter}\D{{0,20}}{target_year}\b", t, re.I):
        return True
    if re.search(rf"Q{target_quarter}\s+F(?:Y|iscal)\s*{target_year}", t, re.I):
        return True

    return False


def looks_like_transcript_link(url, ticker, search_title=""):
    if not url_matches_ticker_intent(url, ticker):
        return False
    if search_title and not title_is_target_company(search_title, ticker):
        return False
    u = url.lower()
    if not any(domain in u for domain in ALLOWED_DOMAINS):
        return False
    # Yahoo hub pages list calls but are not full transcripts.
    if "finance.yahoo.com" in u and re.search(r"/quote/[^/]+/earnings-calls", u):
        return False
    if (
        "transcript" not in u
        and "earnings-call" not in u
        and "earnings/call-transcripts" not in u
        and "earnings-call-transcript" not in u
    ):
        return False
    return _ticker_matches_url_or_context(url, ticker, search_title)


def _parse_datetime_string(raw):
    """Parse common web date strings without pandas (avoids NumPy/Bottleneck env issues)."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None

    # ISO 8601 (datetime.fromisoformat handles most; normalize trailing Z)
    iso = s
    if iso.endswith("Z"):
        iso = iso[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso)
        return dt.replace(tzinfo=None) if dt.tzinfo else dt
    except ValueError:
        pass

    # HTTP-date (e.g. meta or Last-Modified style)
    try:
        dt = parsedate_to_datetime(s)
        return dt.replace(tzinfo=None) if dt.tzinfo else dt
    except (TypeError, ValueError, OverflowError):
        pass

    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue

    return None


def _approx_date_from_earnings_title(title):
    """Map titles like 'Q4 2024 Earnings Call' to a mid-quarter date for cutoff checks."""
    m = re.search(r"Q([1-4])\D{0,8}(\d{4})", title, re.I)
    if not m:
        return None
    q, y = int(m.group(1)), int(m.group(2))
    month = {1: 2, 2: 5, 3: 8, 4: 12}[q]
    return datetime(y, month, 15)


def last_n_calendar_quarters(n, skip_recent=0):
    """
    Oldest → newest. skip_recent steps the anchor back before listing n quarters (e.g. 1 =
    skip the current calendar quarter so we do not search for a quarter that has not been
    reported yet).
    """
    now = datetime.now()
    y, m = now.year, now.month
    cq = (m - 1) // 3 + 1
    for _ in range(max(0, skip_recent)):
        cq -= 1
        if cq == 0:
            cq = 4
            y -= 1
    seq = []
    for _ in range(n):
        seq.append((y, cq))
        cq -= 1
        if cq == 0:
            cq = 4
            y -= 1
    return list(reversed(seq))


def extract_call_date_from_transcript(text):
    """First 'Month D, YYYY' in the body is usually the earnings call date (better than slug date)."""
    if not text:
        return None
    m = re.search(
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s*(\d{4})",
        text[:25000],
        re.I,
    )
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {int(m.group(2))} {m.group(3)}", "%B %d %Y")
    except ValueError:
        return None


def parse_date_from_soup(soup):
    time_node = soup.find("time")
    if time_node:
        dt = time_node.get("datetime", "") or time_node.get_text(" ", strip=True)
        parsed = _parse_datetime_string(dt)
        if parsed:
            return parsed

    for meta_name in ("article:published_time", "og:published_time", "publish-date"):
        node = soup.find("meta", attrs={"property": meta_name}) or soup.find("meta", attrs={"name": meta_name})
        if not node:
            continue
        parsed = _parse_datetime_string(node.get("content", ""))
        if parsed:
            return parsed

    return None


def parse_transcript_page(url, ticker):
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException:
        return None

    soup = BeautifulSoup(r.text, "lxml")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else soup.title.get_text(" ", strip=True) if soup.title else ""
    if not title:
        return None

    if not title_is_target_company(title, ticker):
        return None
    if not url_matches_ticker_intent(url, ticker):
        return None

    current_year = datetime.now().year
    year_match = re.search(r"\b(20\d{2})\b", title)
    title_year = int(year_match.group(1)) if year_match else None

    if title_year and title_year < current_year - 3:
        return None

    fy = _approx_date_from_earnings_title(title)
    article_date = parse_date_from_soup(soup)

    # Prefer the fiscal quarter implied by the title for the rolling window (meta dates are often wrong).
    if fy is not None and fy < CUTOFF_DATE:
        return None

    if fy is None:
        if article_date is not None and article_date < CUTOFF_DATE:
            return None
        if article_date is None:
            if title_year and title_year < current_year - 2:
                return None
            article_date = datetime(title_year, 7, 1) if title_year else datetime.now()
            if article_date < CUTOFF_DATE:
                return None

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    transcript = "\n".join([p for p in paragraphs if p])

    if len(transcript) < 2500:
        return None

    body_date = extract_call_date_from_transcript(transcript)
    report_date = body_date or fy or article_date or datetime.now()
    if report_date < CUTOFF_DATE:
        return None

    return {
        "title": title,
        "date": report_date.strftime("%Y-%m-%d"),
        "transcript": transcript,
        "url": url,
    }


def get_candidate_links(ticker):
    """
    One targeted search pass per calendar quarter so we do not fill the cap with random
    hits before reaching every quarter (the previous behaviour).
    """
    name = TICKER_SEARCH_NAMES.get(ticker, ticker)
    targets = last_n_calendar_quarters(QUARTERS_TO_FETCH, skip_recent=QUARTER_SKIP)
    out = []
    seen_urls = set()

    sym = _listing_symbol_for_search(ticker)
    for y, q in targets:
        found = False
        query_list = [
            f'{name} Q{q} {y} earnings call transcript site:fool.com',
            f'"{name}" (TSX:{sym}) Q{q} {y} earnings call transcript',
            f'"{name}" (NYSE:{sym}) Q{q} {y} earnings call transcript',
            f"{name} Q{q} {y} earnings call transcript site:insidermonkey.com",
            f"{name} Q{q} {y} earnings call transcript site:investing.com",
            f"{ticker} Q{q} {y} earnings call transcript site:fool.com",
            f"{name} Q{q} {y} earnings call transcript site:marketscreener.com",
            f"{name} Q{q} {y} earnings call transcript",
        ]
        for query in query_list:
            for href, stitle in search_links(query):
                if href in seen_urls:
                    continue
                if not result_matches_quarter_target(href, stitle, y, q, ticker):
                    continue
                if not looks_like_transcript_link(href, ticker, search_title=stitle):
                    continue
                seen_urls.add(href)
                out.append(href)
                found = True
                break
            if found:
                break
            time.sleep(0.35)
        time.sleep(max(0.2, REQUEST_DELAY_SECONDS * 0.35))

    return out


def source_from_url(url):
    for d in ALLOWED_DOMAINS:
        if d in url:
            return d
    return "other"


def main():
    try:
        import ddgs  # noqa: F401
    except ImportError:
        print(
            "Install ddgs for search: pip install ddgs\n"
            "(Without it, legacy DuckDuckGo HTML often returns no results.)"
        )

    rows = []
    total_links = 0

    for ticker in TICKERS:
        print(f"Scanning {ticker}")
        links = get_candidate_links(ticker)
        total_links += len(links)
        print(f"  Candidate links: {len(links)}")

        for link in tqdm(links, desc=ticker):
            data = parse_transcript_page(link, ticker)
            if not data:
                time.sleep(REQUEST_DELAY_SECONDS)
                continue

            rows.append(
                {
                    "ticker": ticker,
                    "title": data["title"],
                    "date": data["date"],
                    "transcript": data["transcript"],
                    "url": data["url"],
                    "source": source_from_url(data["url"]),
                }
            )
            time.sleep(REQUEST_DELAY_SECONDS)

    fieldnames = ["ticker", "title", "date", "transcript", "url", "source"]

    def quarter_key(title):
        m = re.search(r"Q([1-4])\D{0,8}(20\d{2})", title or "", re.I)
        return (int(m.group(2)), int(m.group(1))) if m else None

    seen_url = set()
    url_deduped = []
    for r in rows:
        k = (r["ticker"], r["url"])
        if k in seen_url:
            continue
        seen_url.add(k)
        url_deduped.append(r)

    by_quarter = {}
    no_quarter_key = []
    for r in url_deduped:
        qk = quarter_key(r["title"])
        if not qk:
            no_quarter_key.append(r)
            continue
        ky = (r["ticker"], qk)
        prev = by_quarter.get(ky)
        if prev is None or len(r["transcript"]) > len(prev["transcript"]):
            by_quarter[ky] = r

    unique_rows = no_quarter_key + list(by_quarter.values())

    with open("earnings_transcripts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(unique_rows)

    print("Done.")
    print(f"Candidate links checked: {total_links}")
    print(f"Collected {len(unique_rows)} transcripts")


if __name__ == "__main__":
    main()