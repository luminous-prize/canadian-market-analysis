import os
import re
import time
from datetime import datetime, timedelta
from urllib.parse import quote_plus

import pandas as pd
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

ALLOWED_DOMAINS = (
    "fool.com",
    "investing.com",
    "marketscreener.com",
    "finance.yahoo.com",
)

CUTOFF_DATE = datetime.now() - timedelta(days=730)
MAX_RESULTS_PER_QUERY = int(os.getenv("MAX_RESULTS_PER_QUERY", "12"))
MAX_LINKS_PER_TICKER = int(os.getenv("MAX_LINKS_PER_TICKER", "15"))
REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "1.0"))


def search_links(query):
    """
    Search transcript-like links using DuckDuckGo HTML results.
    """
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException:
        return []

    soup = BeautifulSoup(r.text, "lxml")
    links = []
    for a in soup.select("a.result__a"):
        href = a.get("href", "")
        if not href:
            continue
        if "duckduckgo.com/l/?" in href:
            # DDG redirect links sometimes contain uddg=encoded-target.
            m = re.search(r"[?&]uddg=([^&]+)", href)
            if m:
                href = requests.utils.unquote(m.group(1))
        links.append(href)
    return links[:MAX_RESULTS_PER_QUERY]


def looks_like_transcript_link(url, ticker):
    u = url.lower()
    if not any(domain in u for domain in ALLOWED_DOMAINS):
        return False
    if "transcript" not in u and "earnings-call" not in u and "earnings/call-transcripts" not in u:
        return False
    return ticker.lower().replace(".", "") in u.replace(".", "")


def parse_date_from_soup(soup):
    time_node = soup.find("time")
    if time_node:
        dt = time_node.get("datetime", "") or time_node.get_text(" ", strip=True)
        parsed = pd.to_datetime(dt, errors="coerce", utc=False)
        if not pd.isna(parsed):
            return parsed.to_pydatetime().replace(tzinfo=None)

    for meta_name in ("article:published_time", "og:published_time", "publish-date"):
        node = soup.find("meta", attrs={"property": meta_name}) or soup.find("meta", attrs={"name": meta_name})
        if not node:
            continue
        parsed = pd.to_datetime(node.get("content", ""), errors="coerce", utc=False)
        if not pd.isna(parsed):
            return parsed.to_pydatetime().replace(tzinfo=None)

    return None


def parse_transcript_page(url):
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

    article_date = parse_date_from_soup(soup)
    if article_date and article_date < CUTOFF_DATE:
        return None

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    transcript = "\n".join([p for p in paragraphs if p])

    # Heuristic: skip short article summaries that are not full transcripts.
    if len(transcript) < 2500:
        return None

    if article_date is None:
        article_date = datetime.now()

    return {
        "title": title,
        "date": article_date.strftime("%Y-%m-%d"),
        "transcript": transcript,
        "url": url,
    }


def get_candidate_links(ticker):
    queries = [
        f"{ticker} earnings call transcript",
        f"{ticker} q4 earnings call transcript",
        f"{ticker} site:fool.com earnings call transcript",
        f"{ticker} site:investing.com earnings call transcript",
    ]

    out = []
    seen = set()
    for q in queries:
        for link in search_links(q):
            if link in seen:
                continue
            seen.add(link)
            if looks_like_transcript_link(link, ticker):
                out.append(link)
            if len(out) >= MAX_LINKS_PER_TICKER:
                return out
        time.sleep(0.5)
    return out


def source_from_url(url):
    for d in ALLOWED_DOMAINS:
        if d in url:
            return d
    return "other"


def main():
    rows = []
    total_links = 0

    for ticker in TICKERS:
        print(f"Scanning {ticker}")
        links = get_candidate_links(ticker)
        total_links += len(links)
        print(f"  Candidate links: {len(links)}")

        for link in tqdm(links, desc=ticker):
            data = parse_transcript_page(link)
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

    if rows:
        df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "url"])
    else:
        df = pd.DataFrame(columns=["ticker", "title", "date", "transcript", "url", "source"])
    df.to_csv("earnings_transcripts.csv", index=False)

    print("Done.")
    print(f"Candidate links checked: {total_links}")
    print(f"Collected {len(df)} transcripts")


if __name__ == "__main__":
    main()