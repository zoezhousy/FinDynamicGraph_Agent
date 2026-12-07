"""Small, explicitly selected issuer corpus; not an exhaustive news archive."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup

from src.eval.records import write_json
from src.eval.thesis_sources import SourceRecord, LocalEvidence

SEEDS = [
    ("0005.HK", "https://www.hsbc.com/news-and-views/news/hsbc-news-archive/hsbc-buys-silicon-valley-bank-uk"),
    ("0005.HK", "https://www.hsbc.com/news-and-views/news/hsbc-news-archive/canada-sale-completes"),
    ("0700.HK", "https://www.tencent.com/tencent-unveils-new-ai-upgrades-proprietary-innovations-and-global-solutions/"),
    ("0700.HK", "https://www.tencent.com/zh-hk/mobily-tencent-to-spearhead-global-digital-ecosystem-in-saudi-arabia/"),
    ("0700.HK", "https://www.tencent.com/zh-cn/tencent-and-comeback-bring-healthy-gaming-to-singapore-heartlands-at-the-2023-digital-for-life-festival/"),
    ("0700.HK", "https://www.tencent.com/tencent-announces-global-rollout-of-scenario-based-ai-capabilities-to-accelerate-industrial-efficiency/"),
    ("1299.HK", "https://www.aia.com/en/media-centre/press-releases/2024/aia-group-press-release-20240712"),
    ("1299.HK", "https://www.aia.com/en/media-centre/press-releases/2025/aia-group-press-release-20251104"),
    ("9988.HK", "https://www.prnewswire.com/news-releases/alibabacom-teams-up-with-uefa-euro-2024-as-official-b2b-e-commerce-partner-to-elevate-sme-success-302166839.html"),
    ("0883.HK", "https://www.cnoocltd.com/english/presscenter/pressreleases/2024/202412/t20241214_102073.html"),
]
HOSTS = {"www.hsbc.com": "0005.HK", "www.tencent.com": "0700.HK",
         "www.aia.com": "1299.HK", "www.prnewswire.com": "9988.HK", "www.cnoocltd.com": "0883.HK"}


def parse_issuer_html(ticker, url, html):
    """Use article-local visible date/body, excluding navigation/recommendations."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or HOSTS.get(parsed.hostname) != ticker or parsed.query or parsed.fragment:
        raise ValueError("Expected a clean, matching official issuer HTTPS URL")
    soup = BeautifulSoup(html, "html.parser")
    if parsed.hostname == "www.hsbc.com":
        body = soup.select_one("main .article-sublayout")
        stamp = soup.select_one("main .link-to-author-page__date")
        formats = ("%d %b %Y",)
    elif parsed.hostname == "www.tencent.com":
        article = soup.select_one("main article")
        body = article.select_one(".entry-content") if article else None
        stamp = article.select_one("header .entry-date") if article else None
        formats = ("%B %d, %Y", "%Y年%m月%d日")
    elif parsed.hostname == "www.aia.com":
        body = soup.select_one(".body-text")
        stamp = soup.select_one(".cmp-contenthero__description-text.date")
        formats = ("%d %B %Y",)
    elif parsed.hostname == "www.prnewswire.com":
        # This adapter is restricted to the explicitly reviewed Alibaba release.
        if (ticker, url) not in SEEDS:
            raise ValueError("Unreviewed distributor article/company attribution")
        body = soup.select_one(".release-body")
        stamp = next((p for p in soup.select("p.mb-no") if re.match(r"[A-Z][a-z]{2} \d{2}, 20\d{2}", p.get_text(strip=True))), None)
        formats = ("%b %d, %Y",)
    else:
        body = soup.select_one(".TRS_UEDITOR")
        stamp = body
        formats = ("%B %d, %Y",)
    if body is None or stamp is None:
        raise ValueError("Missing article body or publication date")
    date_text = stamp.get_text(" ", strip=True)
    if parsed.hostname == "www.aia.com":
        date_text = re.sub(r"\s+\d+-min read.*$", "", date_text)
    elif parsed.hostname == "www.prnewswire.com":
        date_text = date_text[:12]
    elif parsed.hostname == "www.cnoocltd.com":
        matched = re.match(r"\(Hong Kong, ([A-Za-z]+ \d{1,2}, 20\d{2})\)", date_text)
        if not matched:
            raise ValueError("Missing dated issuer dateline")
        date_text = matched.group(1)
    day = None
    for fmt in formats:
        try:
            day = datetime.strptime(date_text, fmt).date()
            break
        except ValueError:
            pass
    if day is None or not 2023 <= day.year <= 2025:
        raise ValueError("Unknown or out-of-protocol publication date")
    # UTC next-day midnight is conservative even for these publishers' local days.
    available = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    for tag in body.select("script,style,nav,aside,form"):
        tag.decompose()
    # Normalize HTML layout whitespace before model input and content hashing.
    # Raw HTML remains saved independently for provenance checks.
    text = " ".join(body.get_text(" ", strip=True).split())
    if len(text) < 100:
        raise ValueError("Article body is empty or truncated")
    title = soup.select_one("h1")
    if parsed.hostname == "www.cnoocltd.com":
        title = soup.select_one(".x_xl_title")
    title_text = title.get_text(" ", strip=True) if title else ""
    record = SourceRecord(ticker=ticker, source_type="local_news", source=url,
                          document_id=url, version=sha256(text.encode()).hexdigest(),
                          language=("bilingual" if "/zh-cn/" in url else "zh-Hant") if re.search(r"[\u4e00-\u9fff]", title_text) else "en",
                          published_at=available.isoformat(), text=title_text + "\n" + text)
    return record.model_dump(), {"url": url, "ticker": ticker, "title": title_text,
        "publication_date": day.isoformat(), "availability_policy": "next_day_00_UTC_date_only",
        "body_sha256": sha256(text.encode()).hexdigest(), "text_normalization": "html_whitespace_v1"}


def collect_public_disclosures(output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    accepted, rejected, provenance = [], [], []
    with requests.Session() as session:
        for ticker, url in SEEDS:
            try:
                response = session.get(url, timeout=30, allow_redirects=False)
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError("Redirect or non-document response")
                record, audit = parse_issuer_html(ticker, url, response.content)
                raw_path = output / (sha256(url.encode()).hexdigest() + ".html")
                raw_path.write_bytes(response.content)
                audit.update(raw_file=raw_path.name, raw_sha256=sha256(response.content).hexdigest(),
                             retrieved_at=datetime.now(timezone.utc).isoformat())
                accepted.append(record)
                provenance.append(audit)
            except Exception as exc:
                rejected.append({"ticker": ticker, "url": url, "error_type": type(exc).__name__})
    if accepted:
        parsed = LocalEvidence(accepted)
        if parsed.rejected:
            raise ValueError("Collected records failed source validation")
    write_json(output / "evidence.json", accepted)
    report = {"n_sources": len(accepted), "rejected": rejected, "sources": provenance,
        "selection": "manually_selected_issuer_and_issuer_distributed_seed_corpus_not_exhaustive",
        "coverage": [{"ticker": t, "n_documents": sum(r["ticker"] == t for r in accepted),
                      "years": sorted({r["published_at"][:4] for r in accepted if r["ticker"] == t})}
                     for t in ("0005.HK", "0700.HK", "9988.HK", "3690.HK", "1299.HK", "0939.HK", "0941.HK", "1398.HK", "0883.HK", "3988.HK")],
        "limitations": ["Selected issuer coverage only; no full-universe or monthly coverage claim.",
                        "Current historical pages; original archived versions are not independently verified.",
                        "Relation extraction and independent verification are required before graph admission."]}
    write_json(output / "collection_report.json", report)
    return report
