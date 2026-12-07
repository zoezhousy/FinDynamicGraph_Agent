"""Paired 2025 HSI forecasts with report text and recent verified relations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import re
from threading import Event
from urllib.parse import urlsplit

from neo4j import GraphDatabase

from src.eval.execution import capture_execution
from src.eval.hsi_daily import analyze, direct_context, validate_inputs
from src.eval.hsi_direct_frozen import explicit_business_relations, frozen_snapshot
from src.eval.prediction_review import classification_metrics
from src.eval.protocol import available_time, decision_cutoff
from src.eval.records import RunRecorder, code_identity, digest, model_identity, write_json
from src.eval.research_safety import public_value
from src.eval.thesis_sources import LocalEvidence
from src.kg.collaboration import GraphLedger, evidence_corpus
from src.kg.thesis_paths import freeze_graph
from src.llm.client import LLMConfig, OpenAICompatibleClient

TICKERS = ("0005.HK", "0700.HK", "0883.HK", "3690.HK", "1299.HK")
WINDOW = 30
REPORT_NS = "expanded_public_20261118_01"
RELATION_STATES = {
    "0700.HK": "issuer_event_pairs_20261119_01",
    "0883.HK": "hkex_2025_targeted_relation_corrected_20261119_02",
}
TOPICS = re.compile(r"profit|revenue|operating|financial results|acqui|partner|dividen|outlook|risk", re.I)


def freeze_database(database, target, tickers=TICKERS):
    if target.exists():
        raise FileExistsError(target)
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(
            os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])) as driver:
        with driver.session(database=database) as session:
            report_rows = session.run("""
                MATCH (a:ResearchDisclosureIndex {namespace:$ns})-[:HAS_REPORT_DOCUMENT]->
                    (d:ResearchDisclosureDocument)-[:HAS_PAGE]->(p:ResearchDisclosurePage)
                WHERE a.ticker IN $tickers AND d.total_pages >= 15
                      AND p.page_number >= 2 AND p.page_number <= 30 AND size(p.text) >= 500
                RETURN a.ticker AS ticker, a.title AS title, a.source_url AS url,
                       toString(a.published_at) AS published_at, d.document_id AS document_id,
                       d.sha256 AS version, p.page_number AS page, left(p.text, 1600) AS text
                """, ns=REPORT_NS, tickers=list(tickers)).data()
            by_document = {}
            for row in report_rows:
                key = (row["ticker"], row["document_id"])
                rank = (len(TOPICS.findall(row["text"])), -row["page"])
                if key not in by_document or rank > by_document[key][0]:
                    by_document[key] = (rank, row)
            states = {}
            for ticker, namespace in RELATION_STATES.items():
                state_id = f"research:{namespace}:{digest(ticker)[:16]}:state"
                item = session.run("""
                    MATCH (s:ResearchGraphState {research_id:$id})
                    RETURN s.payload AS payload, s.state_digest AS digest
                    """, id=state_id).single(strict=True)
                state = json.loads(item["payload"])
                if digest(state) != item["digest"] or state["ticker"] != ticker:
                    raise ValueError("Relation state failed readback check")
                states[ticker] = state
    frozen = {"reports": sorted((value[1] for value in by_document.values()),
                                key=lambda r: (r["ticker"], r["published_at"], r["document_id"])),
              "states": states, "database": database, "relation_namespaces": RELATION_STATES,
              "report_namespace": REPORT_NS}
    write_json(target, frozen)
    return frozen


def contexts(ticker, day, tape, state, reports, event_state):
    cutoff = decision_cutoff(day)
    snapshot = frozen_snapshot(ticker, day, tape, state)
    eligible = sorted((row for row in reports if available_time(row["published_at"]) < cutoff),
                      key=lambda r: (available_time(r["published_at"]), r["document_id"]), reverse=True)[:2]
    if eligible:
        rows = [{"ticker": ticker, "source_type": "hkexnews", "source": r["url"],
                 "document_id": f'{r["document_id"]}:p{r["page"]}', "version": r["version"],
                 "language": "en", "published_at": r["published_at"],
                 "text": f'{r["title"]} | p. {r["page"]} | {r["text"]}'} for r in eligible]
        source = LocalEvidence(rows).snapshot(ticker, cutoff)
        corpus, _ = evidence_corpus(source, ticker, cutoff, strict=True)
        snapshot["evidences"].extend(corpus)
    facts, claims = [], []
    if event_state is not None:
        ledger = GraphLedger(ticker, event_state, strict_cutoff=True)
        ext = freeze_graph(ledger, {"evidences": list(ledger.state["evidences"].values())}, cutoff, limit=7)
        facts = explicit_business_relations(ext, cutoff, max_age_days=WINDOW)
        if facts:
            ids = {eid for fact in facts for eid in fact["evidence_ids"]}
            claim_ids = {fact["claim_id"] for fact in facts}
            claims = [row for row in ext["claims"] if row["entity_id"] in claim_ids]
            present = {row["evidence_id"] for row in snapshot["evidences"]}
            snapshot["evidences"].extend(row for row in ext["evidences"]
                                         if row["evidence_id"] in ids - present)
    base = direct_context(snapshot, cutoff)
    if not base["paths"]:
        raise ValueError("No technical or verified direct path")
    graph_snapshot = {**snapshot, "claims": snapshot["claims"] + claims}
    graph_context = {**base, "claims": graph_snapshot["claims"], "verified_business_relations": facts} if facts else base
    return snapshot, base, graph_snapshot, graph_context, eligible, facts


def metrics(pairs, arm):
    return classification_metrics([{"label": r["label"], "direction": r[arm]}
                                   for r in pairs if r["label"] is not None])


def run(bundle, frozen, output, run_id, workers, resume, *, all_constituents=False,
        validate_only=False, relation_coverage=None):
    universe, tape, _ = validate_inputs(bundle["universe"], bundle["market"], [])
    tickers = tuple(universe) if all_constituents else TICKERS
    test_days = [day for day in tape.sessions if day.startswith("2025-")]
    following = dict(zip(tape.sessions, tape.sessions[1:]))
    keys = [(t, day) for day in test_days for t in tickers]
    by_ticker = {t: [r for r in frozen["reports"] if r["ticker"] == t] for t in tickers}
    selection = None
    if relation_coverage is not None:
        selection = {}
        for ticker, day in keys:
            _, _, _, _, _, facts = contexts(ticker, day, tape, bundle["states"][ticker],
                                            by_ticker[ticker], frozen["states"].get(ticker))
            if facts:
                selection.setdefault(ticker, {})[day] = [fact["claim_id"] for fact in facts]
        if not selection or selection != {ticker: days for ticker, days in relation_coverage.items() if days}:
            raise ValueError("Frozen relation coverage differs from selected stock-days or claim IDs")
        keys = [(ticker, day) for ticker, day in keys if day in selection.get(ticker, {})]
    if validate_only:
        if not test_days or not set(tickers) <= bundle["states"].keys():
            raise ValueError("Missing test calendar or frozen stock state")
        missing_market = [(ticker, day) for ticker, day in keys
                          if tape.prices.get((ticker, day), {}).get("close") is None]
        coverage = {}
        for ticker in tickers:
            reports = [available_time(row["published_at"]) for row in frozen["reports"]
                       if row["ticker"] == ticker]
            coverage[ticker] = {
                "frozen_reports": len(reports),
                "decisions_with_report": sum(any(published < decision_cutoff(day)
                                                 for published in reports) for day in test_days),
                "verified_relation_state": ticker in frozen["states"],
            }
        print(json.dumps({"expected": len(keys), "missing_market": missing_market,
                          "coverage": coverage}))
        return
    config = LLMConfig.from_env()
    endpoint = urlsplit(config.api_base)
    if endpoint.scheme != "https" or endpoint.hostname != "api.deepseek.com":
        raise ValueError("Expected approved DeepSeek endpoint")
    config.deepseek_thinking = "disabled"
    identity = {"protocol": "hsi_report_full_v1", "bundle_digest": digest(bundle),
                "frozen_digest": digest(frozen), "code": code_identity(), "tickers": list(tickers),
                "dates": test_days, "model": model_identity(OpenAICompatibleClient(config)),
                "window_days": WINDOW, "budget": 8192, "sentiment": "disabled",
                "same_prompt": "share the same forecast when no extra relation is present"}
    if selection is not None:
        identity["relation_coverage"] = selection
    recorder = RunRecorder(output, identity, run_id=run_id, resume=resume)
    stop = Event()

    def one(key):
        ticker, day = key
        snap, base, graph, extra, reports, facts = contexts(
            ticker, day, tape, bundle["states"][ticker], by_ticker[ticker],
            frozen["states"].get(ticker))
        report_ids = [{"document_id": r["document_id"], "page": r["page"],
                       "published_at": r["published_at"]} for r in reports]
        common = {"ticker": ticker, "day": day, "reports": report_ids,
                  "relation_count": len(facts), "source_policy": "strictly before decision cutoff"}
        outputs, history = {}, []
        arms = [("direct", snap, base)]
        if facts:
            arms.append(("graph", graph, extra))
        for arm, snapshot, context in arms:
            inputs = {**common, "snapshot_digest": digest(snapshot), "context_digest": digest(context)}
            old = recorder.previous(ticker, day, arm, inputs)
            if old and old["status"] == "success":
                history.append(old)
                outputs[arm] = old["row"]["direction"]
                continue
            if stop.is_set():
                continue
            result, status = None, "failed"
            with capture_execution() as capture:
                try:
                    forecast = analyze(ticker, day, snapshot, context,
                                       {"status": "disabled", "score": None},
                                       OpenAICompatibleClient(config))
                    if capture.issues:
                        raise ValueError("Degraded analyst output")
                    result = {**forecast.prediction(), "forecast": forecast.model_dump()}
                    status = "success"
                    outputs[arm] = result["direction"]
                except Exception as exc:
                    code = getattr(getattr(exc, "response", None), "status_code", None)
                    capture.issues.append({"stage": "prediction", "error_type": type(exc).__name__,
                                           "http_status": code})
                    if code in (401, 402, 403):
                        stop.set()
            history.append(recorder.save(ticker, day, arm, inputs, status=status, row=result,
                                         calls=public_value(capture.calls), issues=capture.issues,
                                         previous=old))
        if not facts and "direct" in outputs:
            outputs["graph"] = outputs["direct"]
        nxt = following.get(day)
        close = tape.prices.get((ticker, day), {}).get("close")
        future = tape.prices.get((ticker, nxt), {}).get("close")
        label = ("UP" if future > close else "DOWN") if nxt and nxt.startswith("2025") and close is not None and future is not None else None
        return {**common, "label": label, "shared_prompt": not facts, **outputs}, history

    print(json.dumps({"expected": len(keys), "reports_frozen": len(frozen["reports"])}), flush=True)
    records, cases = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, history in pool.map(one, keys):
            cases.append(row)
            records.extend(history)
            if len(cases) % 50 == 0:
                print(json.dumps({"processed": len(cases), "direct_success": sum("direct" in r for r in cases),
                                  "paired": sum("direct" in r and "graph" in r for r in cases)}), flush=True)
    pairs = [row for row in cases if "direct" in row and "graph" in row]
    exposed = [row for row in pairs if row["relation_count"]]
    usage = Counter()
    errors = Counter()
    for record in records:
        for call in record["calls"]:
            usage.update(call.get("usage", {}))
        if record["status"] != "success":
            errors.update(str(issue.get("http_status") or issue.get("error_type")) for issue in record["issues"])
    summary = {
        "expected": len(keys), "direct_success": sum("direct" in r for r in cases),
        "graph_success": sum("graph" in r for r in cases), "paired_forecasts": len(pairs),
        "labelled_expected": sum(r["label"] is not None for r in cases),
        "expected_graph_exposure": sum(r["relation_count"] > 0 for r in cases),
        "report_exposed_pairs": sum(bool(r["reports"]) for r in pairs),
        "shared_forecasts": len(pairs) - len(exposed), "independent_graph_pairs": len(exposed),
        "all_matched": {arm: metrics(pairs, arm) for arm in ("direct", "graph")},
        "relation_exposed_matched": {arm: metrics(exposed, arm) for arm in ("direct", "graph")},
        "by_ticker": {t: {arm: metrics([r for r in pairs if r["ticker"] == t], arm)
                         for arm in ("direct", "graph")} for t in tickers},
        "failed_calls_by_type": dict(errors), "usage_for_current_task_records": dict(usage),
    }
    recorder.finish(records)
    write_json(recorder.path / "paired_predictions.json", cases)
    write_json(recorder.path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--database", default="hsi-research-20261118")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--all-constituents", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--relation-coverage", type=Path,
                        help="Run only the stock-days in the audited coverage file's after mapping")
    args = parser.parse_args()
    if args.validate_only and not args.frozen.is_file():
        parser.error("--validate-only requires an existing frozen report bundle")
    if not args.validate_only and not args.run_id:
        parser.error("--run-id is required for model runs")
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    tickers = tuple(row["ticker"] for row in bundle["universe"]["constituents"]) if args.all_constituents else TICKERS
    frozen = (json.loads(args.frozen.read_text(encoding="utf-8")) if args.frozen.exists()
              else freeze_database(args.database, args.frozen, tickers))
    run(bundle, frozen, args.output_dir, args.run_id, args.workers, args.resume,
        all_constituents=args.all_constituents, validate_only=args.validate_only,
        relation_coverage=json.loads(args.relation_coverage.read_text(encoding="utf-8"))["after"]
        if args.relation_coverage else None)
