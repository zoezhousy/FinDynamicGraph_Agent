"""Replay the five- or ten-stock HSI forecasts as next-session intraday portfolios."""

import argparse
from datetime import date
import json
from math import isfinite
from pathlib import Path

import numpy as np

from src.eval.prediction_review import FrozenForecast
from src.eval.records import digest, write_json
from src.sim.thesis_portfolio import MarketTape

METHODS = {
    "direct": "Four analysts + reports",
    "graph": "Four analysts + reports + relations",
    "momentum": "Historical momentum",
    "xgboost": "XGBoost",
    "equal_weight": "Equal-weight long-only reference",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index(rows):
    indexed = {(row["ticker"], row["day"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate stock-day")
    return indexed


def forecast_scores(run, manifest):
    scores = {}
    for path in sorted((run / "tasks").glob("*.json")):
        task = read(path)
        inputs = task["inputs"]
        ticker, day, arm = task["ticker"], task["trade_date"], task["system"]
        key = ticker, day, arm
        if (task["run_id"] != manifest["run_id"] or digest(inputs) != task["input_digest"]
                or (inputs["ticker"], inputs["day"]) != (ticker, day) or key in scores
                or arm not in ("direct", "graph") or task["status"] != "success"):
            raise ValueError(f"Invalid source task {path.name}")
        row = task["row"]
        forecast = FrozenForecast.model_validate(row["forecast"])
        prediction = forecast.prediction()
        if ((forecast.ticker, forecast.date) != (ticker, day)
                or any(row[k] != v for k, v in prediction.items())
                or not isfinite(prediction["score"])):
            raise ValueError(f"Source forecast failed replay: {key}")
        scores[key] = prediction, inputs["relation_count"]
    return scores


def holdings(scores):
    if not all(isfinite(value) for value in scores.values()):
        raise ValueError("Holdings require finite ranking scores")
    order = sorted(scores, key=lambda ticker: (-scores[ticker], ticker))
    count = len(order) * 2 // 5
    weight = 0.5 / count
    return {**dict.fromkeys(order[:count], weight), **dict.fromkeys(order[-count:], -weight)}


def metrics(returns, nav):
    annual_scale = np.sqrt(252)
    volatility = returns.std(ddof=1)
    total = nav[-1] - 1
    return {
        "cumulative_return": total,
        "annualized_return": nav[-1] ** (252 / len(returns)) - 1,
        "annualized_volatility": annual_scale * volatility,
        "sharpe_zero_rf": annual_scale * returns.mean() / volatility if volatility else None,
        "max_drawdown": (nav / np.maximum.accumulate(nav) - 1).min(),
        "daily_win_rate": (returns > 0).mean(),
    }


def plot(days, curves, output, stock_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator
    from matplotlib.ticker import PercentFormatter

    dates = [date.fromisoformat(day) for day in days]
    styles = {
        "direct": ("#0072B2", "-", 2.0),
        "graph": ("#D55E00", "--", 1.7),
        "momentum": ("#7B3294", "-", 1.1),
        "xgboost": ("#00856A", "-", 1.1),
        "equal_weight": ("#3E4449", ":", 1.6),
    }
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
        for method, label in METHODS.items():
            color, line, width = styles[method]
            ax.plot(dates, curves[method] - 1, label=label, color=color,
                    linestyle=line, linewidth=width)
        ax.axhline(0, color="#a4a4a4", linewidth=0.8, zorder=0)
        ax.set(title=f"Cumulative returns on {stock_count} Hang Seng constituents",
               ylabel="Cumulative return", xlabel="2025 execution date")
        ax.xaxis.set_major_locator(MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(DateFormatter("%b"))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlim(dates[0], dates[-1])
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        fig.savefig(output / "cumulative_returns.png", dpi=240)
        fig.savefig(output / "cumulative_returns.pdf")
        plt.close(fig)


def overlay_scores(run_dir, base_identity, pairs, scores):
    manifest = read(run_dir / "manifest.json")
    identity = manifest["identity"]
    if (digest(identity) != manifest["identity_digest"]
            or any(identity.get(field) != base_identity.get(field) for field in
                   ("protocol", "bundle_digest", "dates", "tickers", "model", "window_days",
                    "budget", "sentiment"))):
        raise ValueError("New and saved forecasts must use the same panel and model settings")
    expected = {(ticker, day): len(claims) for ticker, days in identity["relation_coverage"].items()
                for day, claims in days.items()}
    incoming = index(read(run_dir / "paired_predictions.json"))
    new_scores = forecast_scores(run_dir, manifest)
    if (not expected or incoming.keys() != expected.keys()
            or not expected.keys() <= pairs.keys()
            or not {key for key, row in pairs.items() if not row["shared_prompt"]} <= expected.keys()
            or new_scores.keys() != {(*key, arm) for key in expected for arm in ("direct", "graph")}):
        raise ValueError("Expected complete predictions for all expanded relation stock-days")
    for key, row in incoming.items():
        if (row["shared_prompt"] or row["relation_count"] != expected[key]
                or row["reports"] != pairs[key]["reports"]
                or row["label"] != pairs[key]["label"]):
            raise ValueError(f"Changed report batch, labels or graph exposure for {key}")
    pairs.update(incoming)
    scores.update(new_scores)
    return {"run_id": manifest["run_id"], "frozen_digest": identity["frozen_digest"],
            "new_stock_days": len(expected), "reused_stock_days": len(pairs) - len(expected)}


def run(inputs, run_dir, output, *, overlay_run=None):
    bundle = read(inputs / "inputs.json")
    manifest = read(run_dir / "manifest.json")
    identity = manifest["identity"]
    if (digest(identity) != manifest["identity_digest"] or identity.get("relation_coverage")
            or identity["protocol"] != "hsi_report_full_v1" or identity["bundle_digest"] != digest(bundle)):
        raise ValueError("Market and forecast runs must share the same frozen inputs")
    tape = MarketTape(bundle["market"])
    dates = [day for day in tape.sessions if day.startswith("2025-")]
    tickers = sorted(set(identity["tickers"]))
    if identity["dates"] != dates or len(tickers) not in (5, 10) or len(identity["tickers"]) != len(tickers):
        raise ValueError("Expected complete 2025 calendar and five or ten distinct tickers")
    per_leg = len(tickers) * 2 // 5
    paired_rows = read(run_dir / "paired_predictions.json")
    pairs = index(paired_rows)
    scores = forecast_scores(run_dir, manifest)
    expected = {(ticker, day) for day in dates for ticker in tickers}
    if pairs.keys() != expected:
        raise ValueError("Incomplete paired forecast coverage")
    required = {(ticker, day, "direct") for ticker, day in expected}
    required.update((ticker, day, "graph") for (ticker, day), pair in pairs.items()
                    if not pair["shared_prompt"])
    if scores.keys() != required:
        raise ValueError("Paired task records differ from the expected arms")
    overlay = overlay_scores(overlay_run, identity, pairs, scores) if overlay_run else None
    baseline_rows = read(inputs / "baseline_predictions.json")
    feature_rows = read(inputs / "features.json")
    baselines = index(baseline_rows)
    features = index(feature_rows)
    daily, ties = [], dict.fromkeys(("direct", "graph", "momentum", "xgboost"), 0)
    for signal, execution in zip(dates, dates[1:]):
        rankings = {method: {} for method in ties}
        stock_returns, exposed = {}, []
        for ticker in tickers:
            key = ticker, signal
            pair = pairs[key]
            direct, relation_count = scores[(*key, "direct")]
            graph, graph_count = (direct, relation_count) if pair["shared_prompt"] else scores[(*key, "graph")]
            if (relation_count != pair["relation_count"] or graph_count != relation_count
                    or direct["direction"] != pair["direct"] or graph["direction"] != pair["graph"]
                    or pair["shared_prompt"] != (relation_count == 0)):
                raise ValueError(f"Inconsistent paired forecasts for {key}")
            if relation_count:
                exposed.append(ticker)
            price = tape.prices[ticker, execution]
            close, open_ = price["close"], price["open"]
            prior_close = tape.prices[key]["close"]
            if close is None or open_ is None or prior_close is None:
                raise ValueError(f"Missing price for {key} or its execution session")
            label = "UP" if close > prior_close else "DOWN"
            baseline = baselines[key]
            momentum = features[key]["returns"][0]
            if (label != pair["label"] or label != baseline["label"]
                    or ("UP" if momentum > 0 else "DOWN") != baseline["momentum"]):
                raise ValueError(f"Label or momentum mismatch for {key}")
            stock_returns[ticker] = close / open_ - 1
            for method, score in zip(rankings, (direct["score"], graph["score"], momentum,
                                               baseline["probability_up"]), strict=True):
                rankings[method][ticker] = score
        weights = {method: holdings(ranking) for method, ranking in rankings.items()}
        weights["equal_weight"] = dict.fromkeys(tickers, 1 / len(tickers))
        for method, ranking in rankings.items():
            ordered = sorted(ranking.values())
            ties[method] += (ordered[per_leg - 1] == ordered[per_leg]
                             or ordered[-per_leg - 1] == ordered[-per_leg])
        returns = {method: sum(weight * stock_returns[ticker] for ticker, weight in positions.items())
                   for method, positions in weights.items()}
        daily.append({"decision_date": signal, "execution_date": execution, "exposed_tickers": exposed,
                      "stock_returns": stock_returns, "scores": rankings, "weights": weights,
                      "returns": returns})

    results, curves = {}, {}
    for method in METHODS:
        returns = np.array([row["returns"][method] for row in daily])
        nav = np.concatenate(([1.0], np.cumprod(1 + returns)))
        if not np.all(np.isfinite(nav) & (nav > 0)):
            raise ValueError(f"Invalid wealth index for {method}")
        results[method] = metrics(returns, nav)
        curves[method] = nav
    for i, row in enumerate(daily, 1):
        row["cumulative_returns"] = {method: nav[i] - 1 for method, nav in curves.items()}
    summary = {
        "protocol": "hsi_cumulative_intraday_v1", "source_run": manifest["run_id"],
        "input_digest": digest(bundle), "forecasts_digest": digest(sorted(scores.items())),
        "paired_digest": digest(list(pairs.values())), "baseline_digest": digest(baseline_rows),
        "features_digest": digest(feature_rows), "tickers": tickers, "decision_sessions": len(dates),
        "first_execution": daily[0]["execution_date"], "last_execution": daily[-1]["execution_date"],
        "execution_sessions": len(daily), "stock_days": len(daily) * len(tickers),
        "two_names_per_leg": per_leg == 2, "names_per_leg": per_leg,
        "cost_bp": 0, "gross_exposure": 1.0,
        "tail_cutoff_tie_sessions": ties, "verified_source_tasks": len(scores),
        "relation_exposed_stock_days": sum(len(row["exposed_tickers"]) for row in daily),
        "relation_exposed_sessions": sum(bool(row["exposed_tickers"]) for row in daily),
        "graph_weight_change_sessions": sum(row["weights"]["graph"] != row["weights"]["direct"]
                                            for row in daily),
        "metrics": results,
    }
    if overlay is not None:
        summary["overlay"] = overlay
    output.mkdir(parents=True, exist_ok=False)
    plot(dates, curves, output, len(tickers))
    write_json(output / "daily.json", daily)
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs_dir", type=Path)
    parser.add_argument("forecast_run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--overlay-run", type=Path)
    args = parser.parse_args()
    run(args.inputs_dir, args.forecast_run_dir, args.output_dir, overlay_run=args.overlay_run)
