"""Add independently checked public facts to a new HSI experiment freeze."""

import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path

from src.eval.hsi_daily import validate_inputs
from src.eval.hsi_direct_frozen import explicit_business_relations
from src.eval.hsi_report_full import WINDOW
from src.eval.protocol import available_time, decision_cutoff
from src.eval.records import digest, write_json
from src.eval.thesis_sources import LocalEvidence
from src.kg.business_relations import BusinessProposal, METRIC
from src.kg.collaboration import GraphLedger, Verification, evidence_corpus
from src.kg.thesis_paths import freeze_graph


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relation_dates(states, dates):
    covered = {}
    for ticker, state in states.items():
        ledger = GraphLedger(ticker, state, strict_cutoff=True)
        source = {"evidences": list(ledger.state["evidences"].values())}
        covered[ticker] = {}
        for day in dates:
            cutoff = decision_cutoff(day)
            graph = freeze_graph(ledger, source, cutoff, limit=7)
            facts = explicit_business_relations(graph, cutoff, max_age_days=WINDOW)
            if facts:
                covered[ticker][day] = [fact["claim_id"] for fact in facts]
    return covered


def expand(bundle, original, reviewed, output):
    tickers, tape, _ = validate_inputs(bundle["universe"], bundle["market"], [])
    evidence = reviewed["evidence"]
    sources = LocalEvidence(evidence)
    if sources.rejected or not set(sources.by_ticker) <= set(tickers):
        raise ValueError("Expected valid point-in-time sources for the frozen universe")
    indexed = {(row["ticker"], row["document_id"]): row for row in evidence}
    if len(indexed) != len(evidence):
        raise ValueError("Expected one frozen version per stock and document")
    ledgers = {ticker: GraphLedger(ticker, original["states"].get(ticker), strict_cutoff=True)
               for ticker in sources.by_ticker}
    attempts = []
    for row in reviewed["relations"]:
        ticker = row["ticker"]
        selected = [indexed[ticker, document] for document in row["quotes"]]
        published = max(available_time(source["published_at"]) for source in selected)
        cutoff = published + timedelta(seconds=1)
        source = LocalEvidence(selected).snapshot(ticker, cutoff)
        corpus, _ = evidence_corpus(source, ticker, cutoff, limit=len(selected), strict=True)
        metadata = {item["evidence_id"]: item for item in source["evidences"]}
        quotes = {eid: row["quotes"][item["document_id"]] for eid, item in metadata.items()}
        if set(quotes) != {item["evidence_id"] for item in corpus} or not row["review_note"].strip():
            raise ValueError("Missing eligible source or source-review note")
        for item in corpus:
            details = metadata[item["evidence_id"]]
            item.update({key: details[key] for key in
                         ("source", "document_id", "version", "language", "source_fingerprint")})
        relation = BusinessProposal.model_validate({
            **{key: value for key, value in row.items() if key not in {"quotes", "review_note"}},
            "available_at": published, "evidence_ids": list(quotes), "quotes": quotes,
        })
        verification = Verification(proposal_index=0, supported=True, evidence_ids=list(quotes),
                                    reason=row["review_note"])
        result = ledgers[ticker].commit([relation.claim()], [verification], corpus, cutoff)
        attempts.append({"ticker": ticker, "documents": list(row["quotes"]), "delta": result})

    states = {**original["states"], **{ticker: ledger.state for ticker, ledger in ledgers.items()}}
    previous_ids = {claim["entity_id"] for state in original["states"].values()
                    for claim in state["claims"] if claim.get("metric") == METRIC}
    events = [{"ticker": ticker, "claim_id": claim["entity_id"], "kind": claim["predicate"],
               "effective_at": claim["effective_at"], "evidence_ids": claim["evidence_ids"]}
              for ticker, state in states.items() for claim in state["claims"]
              if claim.get("metric") == METRIC and claim["entity_id"] not in previous_ids]
    dates = [day for day in tape.sessions if day.startswith("2025-")]
    training_days = [day for day in tape.sessions if day[:4] in {"2023", "2024"}]
    before = relation_dates(original["states"], dates)
    training = relation_dates(states, training_days)
    after = relation_dates(states, dates)
    coverage = {ticker: {"before": len(before.get(ticker, {})), "after": len(after.get(ticker, {})),
                         "added": len(after.get(ticker, {}).keys() - before.get(ticker, {}).keys()),
                         "changed": sum(ids != before.get(ticker, {}).get(day)
                                        for day, ids in after.get(ticker, {}).items()),
                         "training": len(training.get(ticker, {}))}
                for ticker in tickers}
    grown = {**original, "states": states, "relation_extension": digest(events),
             "relation_input_digest": digest(reviewed)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "inputs.json", {**reviewed, "original_digest": digest(original),
                                      "bundle_digest": digest(bundle), "verification": "offline_source_review"})
    write_json(output / "construction.json", attempts)
    write_json(output / "frozen.json", grown)
    write_json(output / "coverage.json", {"before": before, "after": after, "training": training})
    summary = {"sources": len(evidence), "attempts": len(attempts), "events": events,
               "relations_by_type": dict(Counter(event["kind"] for event in events)), "coverage": coverage,
               "frozen_digest": digest(grown)}
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "original", "evidence", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = expand(read(args.bundle), read(args.original), read(args.evidence), args.output)
    print(json.dumps(result, ensure_ascii=False))
