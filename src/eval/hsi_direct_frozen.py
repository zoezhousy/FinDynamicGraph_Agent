"""Run the direct four-analyst diagnostic on a frozen HSI evidence bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from src.eval.execution import capture_execution
from src.eval.hsi_batch import batch_summary
from src.eval.hsi_daily import analyze, direct_context, snapshot_for, validate_inputs
from src.eval.protocol import available_time, decision_cutoff
from src.eval.records import RunRecorder, code_identity, digest, model_identity, write_json
from src.kg.collaboration import GraphLedger
from src.kg.business_relations import BusinessProposal, RELATIONS
from src.kg.thesis_paths import EvidenceGraph, freeze_graph
from src.llm.client import LLMConfig, OpenAICompatibleClient


def explicit_business_relations(snapshot, cutoff, limit=4, *, max_age_days=None):
    graph = EvidenceGraph(snapshot, cutoff)
    valid = {edge["claim_id"]: edge for links in graph.edges.values()
             for kind, _, edge in links if kind in RELATIONS}
    if max_age_days is not None:
        if max_age_days <= 0:
            raise ValueError("Relation window must be positive")
        from datetime import timedelta
        valid = {key: edge for key, edge in valid.items()
                 if cutoff - available_time(edge["effective_at"]) <= timedelta(days=max_age_days)}
    ordered = sorted(valid.values(), key=lambda e: (e["effective_at"], e["claim_id"]), reverse=True)
    facts = []
    for edge in ordered[:limit]:
        claim = graph.nodes[edge["claim_id"]]
        proposal = BusinessProposal.model_validate_json(claim["text"])
        facts.append({"relation": proposal.relation, "head": proposal.head.name,
                      "tail": proposal.tail.name, "claim_id": edge["claim_id"],
                      "effective_at": edge["effective_at"], "valid_to": edge["valid_to"],
                      "evidence_ids": edge["evidence_ids"], "quotes": edge["quotes"]})
    return facts


def frozen_snapshot(ticker, day, tape, state):
    technical, _ = snapshot_for(ticker, day, tape, None)
    ledger = GraphLedger(ticker, state, strict_cutoff=True)
    external = freeze_graph(ledger, {"evidences": list(ledger.state["evidences"].values())},
                            decision_cutoff(day), limit=7)
    for field in ("claims", "evidences", "relations", "observations", "securities"):
        technical[field].extend(external[field])
    if "business_entities" in external:
        technical["business_entities"] = external["business_entities"]
    return technical


def run(bundle, output, run_id, workers, resume, *, graph_relations=False, pilot_sessions=None):
    market, universe, states = (bundle[key] for key in ("market", "universe", "states"))
    tickers, tape, _ = validate_inputs(universe, market, [])
    ranked = sorted(tickers, key=lambda t: (-len(states[t]["evidences"]), -len(states[t]["claims"]), t))
    selected = ranked[:5]
    dates = [day for day in tape.sessions if day.startswith("2025-")]
    if pilot_sessions is not None:
        if not 1 <= pilot_sessions <= len(dates):
            raise ValueError("Invalid number of pilot sessions")
        dates = dates[:pilot_sessions]
    config = LLMConfig.from_env()
    endpoint = urlsplit(config.api_base)
    if endpoint.scheme != "https" or endpoint.hostname != "api.deepseek.com":
        raise ValueError("Expected the approved DeepSeek HTTPS endpoint")
    config.deepseek_thinking = "disabled"
    identity = {"version": "hsi_direct_frozen_v1", "input_digest": digest(bundle),
                "code": code_identity(), "model": model_identity(OpenAICompatibleClient(config)),
                "tickers": selected, "dates": dates, "budget": 8192,
                "selection": "source count, verified claim count, ticker",
                "sentiment": "disabled"}
    if graph_relations:
        identity["graph_relation_view"] = "latest_four_verified_business_relations_v1"
    recorder = RunRecorder(output, identity, run_id=run_id, resume=resume)
    stop = Event()
    keys = [(ticker, day) for day in dates for ticker in selected]
    print(json.dumps({"selected": selected, "expected": len(keys)}), flush=True)

    def predict(key):
        ticker, day = key
        tech = frozen_snapshot(ticker, day, tape, states[ticker])
        cutoff = decision_cutoff(day)
        inputs = {"ticker": ticker, "day": day, "snapshot_digest": digest(tech)}
        old = recorder.previous(ticker, day, "full", inputs)
        if old and old["status"] == "success":
            return old
        if stop.is_set():
            return None
        client = OpenAICompatibleClient(config)
        client.MAX_RETRIES = 1
        result = None
        status = "failed"
        with capture_execution() as capture:
            try:
                context = direct_context(tech, cutoff)
                if not context["paths"]:
                    raise ValueError("No direct evidence paths")
                facts = explicit_business_relations(tech, cutoff) if graph_relations else []
                if facts:
                    context["verified_business_relations"] = facts
                forecast = analyze(ticker, day, tech, context, {"status": "disabled", "score": None}, client)
                result = {"forecast": forecast.model_dump(), **forecast.prediction(),
                          "explicit_relation_count": len(facts)}
                status = "success"
            except Exception as exc:
                code = getattr(getattr(exc, "response", None), "status_code", None)
                capture.issues.append({"stage": "prediction", "error_type": type(exc).__name__, "http_status": code})
                if code in (401, 402, 403):
                    stop.set()
        return recorder.save(ticker, day, "full", inputs, status=status, row=result,
                             calls=capture.calls, issues=capture.issues, previous=old)

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(predict, keys):
            if record is not None:
                records.append(record)
                if len(records) % 25 == 0:
                    print(json.dumps({"recorded": len(records)}), flush=True)
    recorder.finish(records)
    forecasts = [record["row"]["forecast"] for record in records if record["status"] == "success"]
    write_json(recorder.path / "full_forecasts.json", forecasts)
    summary = batch_summary(forecasts, market, len(keys))
    summary.update(attempted=len(records), unattempted=len(keys) - len(records),
                   failed_attempts=len(records) - len(forecasts), selected=selected)
    summary["n_failed"] = summary["failed_attempts"]
    write_json(recorder.path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--graph-relations", action="store_true")
    parser.add_argument("--pilot-sessions", type=int)
    args = parser.parse_args()
    run(json.loads(args.bundle.read_text(encoding="utf-8")), args.output_dir,
        args.run_id, args.workers, args.resume, graph_relations=args.graph_relations,
        pilot_sessions=args.pilot_sessions)
