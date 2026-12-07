"""Train-only relation freshness and score calibration, with matched 2025 evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from src.eval.execution import capture_execution
from src.eval.hsi_daily import analyze, direct_context, validate_inputs
from src.eval.hsi_direct_frozen import explicit_business_relations, frozen_snapshot
from src.eval.prediction_review import FrozenForecast, classification_metrics
from src.eval.protocol import decision_cutoff
from src.eval.records import RunRecorder, code_identity, digest, model_identity, write_json
from src.eval.research_safety import public_value
from src.llm.client import LLMConfig, OpenAICompatibleClient


WINDOWS = (7, 30, 90)
THRESHOLDS = (-0.05, -0.02, 0.0, 0.02, 0.05)


def spaced(items, count):
    if len(items) <= count:
        return items
    return [items[(2 * index + 1) * len(items) // (2 * count)] for index in range(count)]


def make_cases(tape, states, tickers, year, per_stratum, *, exposure_window=max(WINDOWS)):
    strata = {True: [], False: []}
    for day, following in zip(tape.sessions, tape.sessions[1:]):
        if day[:4] != year or following[:4] != year:
            continue
        for ticker in tickers:
            close = tape.prices.get((ticker, day), {}).get("close")
            future = tape.prices.get((ticker, following), {}).get("close")
            if close is None or future is None:
                continue
            snapshot = frozen_snapshot(ticker, day, tape, states[ticker])
            cutoff = decision_cutoff(day)
            recent = bool(explicit_business_relations(snapshot, cutoff, max_age_days=exposure_window))
            strata[recent].append((ticker, day, "UP" if future > close else "DOWN"))
    return sorted(case for items in strata.values()
                  for case in (items if per_stratum is None else spaced(items, per_stratum)))


def metric(rows, arm, threshold):
    return classification_metrics([
        {"label": row["label"], "direction": "UP" if row[arm]["score"] > threshold else "DOWN"}
        for row in rows
    ])


def choose_threshold(rows, arm):
    return max(THRESHOLDS, key=lambda t: (metric(rows, arm, t)["accuracy"], -abs(t), -t))


def recent_context(base, facts):
    current = {fact["claim_id"] for fact in facts}
    archived = {row["entity_id"] for row in base["claims"]
                if row.get("metric") == "business_relation_v1" and row["entity_id"] not in current}
    return {**base, "claims": [row for row in base["claims"] if row["entity_id"] not in archived],
            "paths": [path for path in base["paths"]
                      if not archived.intersection(path["node_ids"])
                      and all(edge.get("claim_id") not in archived for edge in path["edges"])],
            "verified_business_relations": facts,
            "business_relation_policy": (
                "Use only the listed recent verified relations as business-event direction signals. "
                "Older relations mentioned in source documents are company background."
            )}


def run(bundle, output, run_id, *, workers=4, per_stratum=3, full_test=False, resume=False):
    universe, market, states = (bundle[key] for key in ("universe", "market", "states"))
    universe_tickers, tape, _ = validate_inputs(universe, market, [])
    # Reuse the previously evaluated five-stock diagnostic population verbatim.
    tickers = ["0005.HK", "0700.HK", "0883.HK", "3690.HK", "1299.HK"]
    if not set(tickers) <= set(universe_tickers):
        raise ValueError("The frozen universe does not contain the diagnostic stocks")
    config = LLMConfig.from_env()
    endpoint = urlsplit(config.api_base)
    if endpoint.scheme != "https" or endpoint.hostname != "api.deepseek.com":
        raise ValueError("Expected the approved DeepSeek HTTPS endpoint")
    config.deepseek_thinking = "disabled"
    identity = {"protocol": "hsi_relation_calibration_v1", "input_digest": digest(bundle),
                "code": code_identity(), "model": model_identity(OpenAICompatibleClient(config)),
                "tickers": tickers, "windows": list(WINDOWS), "thresholds": list(THRESHOLDS),
                "per_year_per_stratum": per_stratum, "full_test": full_test, "budget": 8192,
                "selection": "evenly spaced within 90-day training and selected-window test exposure strata",
                "sentiment": "disabled"}
    recorder = RunRecorder(output, identity, run_id=run_id, resume=resume)
    stop = Event()

    def execute(cases, windows):
        def one(case):
            ticker, day, label = case
            snapshot = frozen_snapshot(ticker, day, tape, states[ticker])
            cutoff = decision_cutoff(day)
            base = direct_context(snapshot, cutoff)
            by_context, predictions = {}, {}
            for window in windows:
                if stop.is_set():
                    break
                arm = "direct" if window is None else f"recent_{window}"
                facts = [] if window is None else explicit_business_relations(snapshot, cutoff, max_age_days=window)
                context = recent_context(base, facts) if window is not None else base
                inputs = {"ticker": ticker, "day": day, "context_digest": digest(context),
                          "snapshot_digest": digest(snapshot)}
                old = recorder.previous(ticker, day, arm, inputs)
                if old and old["status"] == "success":
                    predictions[arm] = old["row"]
                    continue
                with capture_execution() as capture:
                    try:
                        if not context["paths"]:
                            raise ValueError("No direct evidence paths")
                        cached = by_context.get(inputs["context_digest"]) if not day.startswith("2025") else None
                        if cached is None:
                            forecast = analyze(ticker, day, snapshot, context,
                                               {"status": "disabled", "score": None},
                                               OpenAICompatibleClient(config))
                        else:
                            forecast = FrozenForecast.model_validate(cached["forecast"])
                        result = {**forecast.prediction(), "forecast": forecast.model_dump(),
                                  "exposure": len(facts), "reused_training_prompt": cached is not None}
                        by_context[inputs["context_digest"]] = result
                        status = "success"
                        predictions[arm] = result
                    except Exception as exc:
                        result, status = None, "failed"
                        http = getattr(getattr(exc, "response", None), "status_code", None)
                        capture.issues.append({"stage": "forecast", "error_type": type(exc).__name__,
                                               "http_status": http})
                        if http in (401, 402, 403):
                            stop.set()
                recorder.save(ticker, day, arm, inputs, status=status, row=result,
                              calls=public_value(capture.calls), issues=capture.issues, previous=old)
            return {"ticker": ticker, "date": day, "label": label, **predictions}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, cases))

    train_cases = [case for year in ("2023", "2024")
                   for case in make_cases(tape, states, tickers, year, per_stratum)]
    print(json.dumps({"training_cases": len(train_cases)}), flush=True)
    train = execute(train_cases, (None, *WINDOWS))
    train_arms = ["direct", *(f"recent_{n}" for n in WINDOWS)]
    complete = [r for r in train if all(arm in r for arm in train_arms)]
    if len(complete) != len(train_cases):
        raise RuntimeError("Training predictions incomplete; resume before freezing calibration")
    if not complete or not any(r[f"recent_{max(WINDOWS)}"]["exposure"] for r in complete):
        raise RuntimeError("No matched training forecasts with relation exposure")
    candidates = []
    for n in WINDOWS:
        arm = f"recent_{n}"
        if not any(row[arm]["exposure"] for row in complete):
            continue
        threshold = choose_threshold(complete, arm)
        candidates.append({"window": n, "threshold": threshold, "training": metric(complete, arm, threshold)})
    best = max(candidates, key=lambda r: (r["training"]["accuracy"], -abs(r["threshold"]), -r["window"]))
    direct_threshold = choose_threshold(complete, "direct")
    frozen = {"selected": best, "direct_threshold": direct_threshold, "candidates": candidates,
              "matched_train": len(complete), "training_expected": len(train_cases),
              "fixed_direct_training": metric(complete, "direct", 0),
              "training_forecast_digest": digest(train)}
    lock = recorder.path / "calibration.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Existing calibration differs from the replayed training result")
    write_json(lock, frozen)
    test_cases = make_cases(tape, states, tickers, "2025", None if full_test else per_stratum,
                            exposure_window=best["window"])
    print(json.dumps({"test_cases": len(test_cases), "calibration": best}), flush=True)
    test = execute(test_cases, (None, best["window"]))
    arm = f'recent_{best["window"]}'
    paired = [r for r in test if "direct" in r and arm in r]
    exposed = [r for r in paired if r[arm]["exposure"]]

    def scores(rows):
        return {"direct_fixed": metric(rows, "direct", 0),
                "direct_calibrated": metric(rows, "direct", direct_threshold),
                "recent_fixed": metric(rows, arm, 0),
                "recent_calibrated": metric(rows, arm, best["threshold"])}

    result = {"scope": "full labelled 2025" if full_test else "stratified 2025 pilot",
              "expected": len(test_cases), "direct_success": sum("direct" in r for r in test),
              "recent_success": sum(arm in r for r in test), "all_matched": scores(paired),
              "relation_exposed_matched": scores(exposed), "calibration": frozen}
    write_json(recorder.path / "paired_predictions.json", [
        {"ticker": row["ticker"], "date": row["date"], "label": row["label"],
         **{key: {k: val[k] for k in ("score", "exposure")}
            for key, val in row.items() if key in ("direct", arm)}} for row in test])
    write_json(recorder.path / "summary.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--per-stratum", type=int, choices=range(1, 51), default=3)
    parser.add_argument("--full-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(json.loads(args.bundle.read_text(encoding="utf-8")), args.output_dir, args.run_id,
        workers=args.workers, per_stratum=args.per_stratum, full_test=args.full_test, resume=args.resume)
