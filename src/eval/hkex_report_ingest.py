"""Download indexed HKEX reports and attach page text to the Neo4j research graph."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlsplit

from neo4j import GraphDatabase
import requests

from src.eval.records import digest, write_json


REPORTS = (
    ("esg", r"\b(?:ESG|sustainability|environmental[, ]+social|corporate social responsibility)\b"),
    ("annual", r"\bannual report\b"),
    ("interim_quarterly", r"\b(?:interim|half.year|quarterly) report\b"),
)
HOSTS = {"www1.hkexnews.hk", "www.hkexnews.hk"}
PDF_LOCK = Lock()


def candidates(catalogue, *, include_event_notices=False):
    with catalogue.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups = REPORTS
            if include_event_notices:
                groups = (*groups, ("event_notice", r"complet(?:ion|ed).*(?:acquisition|disposal|transaction|sale)|(?:acquisition|disposal).*complet(?:ion|ed)|strategic (?:partnership|cooperation)"))
            for kind, pattern in groups:
                if re.search(pattern, row["title"], re.I):
                    yield {**row, "kind": kind,
                           "disclosure_id": "hkex:" + digest([
                               row["ticker"], row["source_url"], row["published_at"]])}
                    break


def extract(row, directory):
    import pymupdf

    url = urlsplit(row["source_url"])
    if url.scheme != "https" or url.hostname not in HOSTS or url.username or url.password:
        raise ValueError("Expected an official HKEX HTTPS link")
    if not url.path.lower().endswith(".pdf"):
        return {"status": "non_pdf_link"}
    for attempt in range(2):
        try:
            with requests.get(row["source_url"], timeout=45, allow_redirects=False) as response:
                response.raise_for_status()
                data = response.content
                if response.status_code != 200 or not data.startswith(b"%PDF-"):
                    return {"status": "not_pdf_response", "http_status": response.status_code}
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
    version = sha256(data).hexdigest()
    path = directory / f"{version}.pdf"
    if not path.exists():
        path.write_bytes(data)
    pages, skipped = [], []
    with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as reader:
        total_pages = len(reader)
        for number, page in enumerate(reader, 1):
            try:
                text = " ".join(page.get_text().split())
            except Exception as exc:
                skipped.append({"page": number, "reason": type(exc).__name__})
                continue
            if not text:
                skipped.append({"page": number, "reason": "no_text"})
                continue
            pages.append({"number": number, "text": text, "digest": sha256(text.encode()).hexdigest()})
    return {"status": "extracted", "sha256": version, "total_pages": total_pages,
            "pages": pages, "skipped_pages": skipped}


def write_document(tx, namespace, row, document):
    doc_id = row["disclosure_id"] + ":" + document["sha256"]
    fields = {"document_id": doc_id, "namespace": namespace, "ticker": row["ticker"],
              "source_url": row["source_url"], "sha256": document["sha256"], "kind": row["kind"],
              "total_pages": document["total_pages"], "extracted_pages": len(document["pages"])}
    record = tx.run("""
        MATCH (a:ResearchDisclosureIndex {namespace:$namespace, disclosure_id:$index})
        MERGE (d:ResearchDisclosureDocument {document_id:$doc_id})
        SET d += $fields, d.published_at = a.published_at
        MERGE (a)-[:HAS_REPORT_DOCUMENT]->(d)
        RETURN d.document_id AS id
        """, namespace=namespace, index=row["disclosure_id"], doc_id=doc_id, fields=fields).single(strict=True)
    if record["id"] != doc_id:
        raise ValueError("Wrong disclosure document")
    tx.run("""
        MATCH (d:ResearchDisclosureDocument {document_id:$id})
        UNWIND $pages AS row
        MERGE (p:ResearchDisclosurePage {document_id:$id, page_number:row.number})
        SET p.text=row.text, p.content_digest=row.digest, p.published_at=d.published_at
        MERGE (d)-[:HAS_PAGE]->(p)
        """, id=doc_id, pages=document["pages"]).consume()
    return doc_id


def ingest(catalogue, output, database, namespace, workers, *, resume=False, include_event_notices=False):
    output.mkdir(parents=True, exist_ok=resume)
    originals = output / "pdf"
    originals.mkdir(exist_ok=resume)
    rows = list({row["disclosure_id"]: row for row in candidates(
        catalogue, include_event_notices=include_event_notices)}.values())
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
                                  auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    records_path = output / "records.json"
    results = json.loads(records_path.read_text(encoding="utf-8")) if resume and records_path.exists() else []
    completed = {row["disclosure_id"] for row in results if row["status"] in ("verified", "no_text")}
    results = [row for row in results if row["disclosure_id"] in completed]
    try:
        with driver.session(database=database) as session, ThreadPoolExecutor(max_workers=workers) as pool:
            session.run("""
                CREATE CONSTRAINT research_hkex_page_id IF NOT EXISTS
                FOR (p:ResearchDisclosurePage) REQUIRE (p.document_id, p.page_number) IS UNIQUE
                """).consume()
            def download(row):
                try:
                    return extract(row, originals)
                except Exception as exc:
                    return {"status": "download_or_parse_failed", "error_type": type(exc).__name__,
                            "http_status": getattr(getattr(exc, "response", None), "status_code", None)}

            pending = {pool.submit(download, row): row for row in rows if row["disclosure_id"] not in completed}
            for future in as_completed(pending):
                row, doc = pending[future], future.result()
                result = {**row, **{k: v for k, v in doc.items() if k != "pages"}}
                if doc["status"] == "extracted":
                    try:
                        doc_id = session.execute_write(write_document, namespace, row, doc)
                        returned = {record["number"]: sha256(record["text"].encode()).hexdigest()
                                    for record in session.run("""
                            MATCH (:ResearchDisclosureIndex {disclosure_id:$index})
                                  -[:HAS_REPORT_DOCUMENT]->(:ResearchDisclosureDocument {document_id:$id})
                                  -[:HAS_PAGE]->(p:ResearchDisclosurePage)
                            RETURN p.page_number AS number, p.text AS text
                            """, id=doc_id, index=row["disclosure_id"])}
                        if returned != {p["number"]: p["digest"] for p in doc["pages"]}:
                            raise ValueError("Readback page digest mismatch")
                        result.update(status="verified" if returned else "no_text",
                                      document_id=doc_id, stored_pages=len(returned))
                    except Exception as exc:
                        result.update(status="graph_write_or_check_failed", error_type=type(exc).__name__)
                results.append(result)
                if len(results) % 10 == 0:
                    print(json.dumps({"processed": len(results), "status": Counter(r["status"] for r in results)}),
                          flush=True)
                write_json(output / "records.json", results)
    finally:
        driver.close()
    summary = {"database": database, "namespace": namespace, "candidates": len(rows),
               "statuses": dict(Counter(r["status"] for r in results)),
               "verified_pages": sum(r.get("stored_pages", 0) for r in results),
               "skipped_pages": sum(len(r.get("skipped_pages", [])) for r in results)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--database", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-event-notices", action="store_true",
                        help="Also import acquisition/disposal completion and strategic partnership notices")
    args = parser.parse_args()
    ingest(args.catalogue, args.output, args.database, args.namespace, args.workers,
           resume=args.resume, include_event_notices=args.include_event_notices)
