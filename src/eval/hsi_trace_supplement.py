"""TRACE-inspired report masking and a descriptive fixed-universe return benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import numpy as np

from src.eval.execution import capture_execution
from src.eval.hsi_daily import analyze, validate_inputs
from src.eval.hsi_report_full import contexts
from src.eval.prediction_review import classification_metrics
from src.eval.protocol import decision_cutoff
from src.eval.records import RunRecorder, code_identity, digest, model_identity, write_json
from src.eval.research_safety import public_value
from src.eval.thesis_sources import LocalEvidence
from src.llm.client import LLMConfig, OpenAICompatibleClient


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark(tickers, tape, market, output):
    dates = [day for day in tape.sessions if day.startswith("2025-")]
    adjusted = {(row["ticker"], row["date"]): row["adjusted_close"] for row in market["prices"]}
    values = np.asarray([[adjusted[t, day] for t in tickers] for day in dates],
                        dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Complete positive adjusted closes are required")
    nav = (values / values[0]).mean(axis=1)
    returns = nav[1:] / nav[:-1] - 1
    daily_vol = returns.std(ddof=1)
    write_json(output / "basket_curve.json", [{"date": day, "cumulative_return": value - 1}
                                             for day, value in zip(dates, nav, strict=True)])
    return {"first": dates[0], "last": dates[-1], "stocks": len(tickers), "sessions": len(dates),
            "daily_observations": len(returns), "total_return": float(nav[-1] - 1),
            "sharpe_zero_rf": float(np.sqrt(252) * returns.mean() / daily_vol),
            "annual_volatility": float(np.sqrt(252) * daily_vol),
            "max_drawdown": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "daily_win_rate": float((returns > 0).mean())}


def masked_input(ticker, cutoff, snapshot, context, reports, count):
    if len(reports) != 2 or count not in (1, 2):
        raise ValueError("Expected two report excerpts and a valid mask count")
    removed = set()
    for row in reports[-count:]:
        source = LocalEvidence([{
            "ticker": ticker, "source_type": "hkexnews", "source": row["url"],
            "document_id": f'{row["document_id"]}:p{row["page"]}', "version": row["version"],
            "language": "en", "published_at": row["published_at"],
            "text": f'{row["title"]} | p. {row["page"]} | {row["text"]}',
        }]).snapshot(ticker, cutoff)
        removed.add(source["evidences"][0]["evidence_id"])
    present = {row["evidence_id"] for row in context["evidences"]}
    needed = {eid for claim in context["claims"] for eid in claim["evidence_ids"]}
    path_nodes = {node for path in context["paths"] for node in path["node_ids"]}
    if not removed <= present or removed & (needed | path_nodes):
        raise ValueError("Mask would remove evidence needed by another input")
    kept = [row for row in context["evidences"] if row["evidence_id"] not in removed]
    return {**snapshot, "evidences": kept}, {**context, "evidences": kept}


def run(bundle, frozen, reference, output, run_id, workers, resume):
    market = bundle["market"]
    tickers, tape, _ = validate_inputs(bundle["universe"], market, [])
    rows = [r for r in read(reference / "paired_predictions.json")
            if r["relation_count"] and r["label"] is not None and "direct" in r and "graph" in r]
    config = LLMConfig.from_env()
    endpoint = urlsplit(config.api_base)
    if endpoint.scheme != "https" or endpoint.hostname != "api.deepseek.com":
        raise ValueError("Expected approved DeepSeek endpoint")
    config.deepseek_thinking = "disabled"
    model = model_identity(OpenAICompatibleClient(config))
    upstream = read(reference / "manifest.json")["identity"]
    if (upstream["model"] != model or upstream["bundle_digest"] != digest(bundle)
            or upstream["frozen_digest"] != digest(frozen)):
        raise ValueError("Reference inputs or model settings differ")
    recorder = RunRecorder(output, {"protocol": "hsi_trace_supplement_v1",
                           "reference": digest(upstream), "cohort": digest(rows),
                           "model": model, "code": code_identity(),
                           "text_masks": [0.5, 1.0], "edge_masks": [0.0, 1.0]},
                           run_id=run_id, resume=resume)
    basket = benchmark(tickers, tape, market, recorder.path)
    sources = {t: [r for r in frozen["reports"] if r["ticker"] == t] for t in tickers}
    stop = Event()

    def one(row):
        ticker, day = row["ticker"], row["day"]
        _, _, snap, ctx, reports, facts = contexts(ticker, day, tape, bundle["states"][ticker],
                                                   sources[ticker], frozen["states"].get(ticker))
        saved = read(reference / "tasks" / (digest([ticker, day, "graph"]) + ".json"))
        if (saved["status"] != "success" or digest(ctx) != saved["inputs"]["context_digest"]
                or digest(snap) != saved["inputs"]["snapshot_digest"] or len(facts) != 1):
            raise ValueError("Reference graph input mismatch")
        predictions, history = {}, []
        for count in (1, 2):
            arm = f"text_{count * 50}"
            snapshot, prompt = masked_input(ticker, decision_cutoff(day), snap, ctx, reports, count)
            inputs = {"ticker": ticker, "day": day, "context_digest": digest(prompt),
                      "snapshot_digest": digest(snapshot), "removed_excerpts": count}
            old = recorder.previous(ticker, day, arm, inputs)
            if old and old["status"] == "success":
                predictions[arm] = old["row"]["direction"]
                history.append(old)
                continue
            if stop.is_set():
                continue
            result, status = None, "failed"
            with capture_execution() as capture:
                try:
                    forecast = analyze(ticker, day, snapshot, prompt, {"status": "disabled", "score": None},
                                       OpenAICompatibleClient(config))
                    if capture.issues:
                        raise ValueError("Degraded analyst output")
                    result = {**forecast.prediction(), "forecast": forecast.model_dump()}
                    predictions[arm] = result["direction"]
                    status = "success"
                except Exception as exc:
                    http = getattr(getattr(exc, "response", None), "status_code", None)
                    capture.issues.append({"stage": "mask_text", "error_type": type(exc).__name__,
                                           "http_status": http})
                    if http in (401, 402, 403):
                        stop.set()
            history.append(recorder.save(ticker, day, arm, inputs, status=status, row=result,
                                         calls=public_value(capture.calls), issues=capture.issues, previous=old))
        return {**row, **predictions}, history

    results, records = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, history in pool.map(one, rows):
            results.append(row)
            records.extend(history)
            if len(results) % 10 == 0:
                print(f"Processed {len(results)}/{len(rows)} stock-days", flush=True)
    complete = [r for r in results if "text_50" in r and "text_100" in r]
    def metrics(population, arm):
        return classification_metrics([{"label": r["label"], "direction": r[arm]} for r in population])
    summary = {"basket": basket, "expected": len(rows), "complete_case_n": len(complete),
               "mask_text_success": {arm: sum(arm in r for r in results) for arm in ("text_50", "text_100")},
               "complete_case": {arm: metrics(complete, arm) for arm in ("graph", "text_50", "text_100", "direct")},
               "edge_only_full_cohort": {"edge_0": metrics(rows, "graph"), "edge_100": metrics(rows, "direct")},
               "edge_definition": "remove the single newly displayed relation and corresponding structured claim",
               "text_definition": "remove older selected report excerpt first; keep relation proof and other inputs"}
    recorder.finish(records)
    write_json(recorder.path / "masked_predictions.json", results)
    write_json(recorder.path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(read(args.bundle), read(args.frozen), args.reference, args.output_dir,
        args.run_id, args.workers, args.resume)
