"""
NeuroFX - REST API Server
Prashant Kumar, Swansea University (2249164)

Flask application that serves predictions from trained NeuroFX models.
Designed to be consumed by the Flutter dashboard or any HTTP client.

Endpoints
    GET  /api/health                    - server status
    GET  /api/pairs                     - list loaded pairs & prices
    GET  /api/models/info               - architecture summary
    GET  /api/predict/demo?pair=EURUSD  - demo prediction (uses cached data)
    GET  /api/predict/all               - predictions for every loaded pair
    GET  /api/metrics?pair=EURUSD       - evaluation results JSON
    GET  /api/metrics/all               - cross-pair results
    GET  /api/feature-importance?pair=X - fundamental-model feature weights

Usage:  python api_server.py
"""

import os, sys, json
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(__file__))

from models_architecture import NeuroFXForecaster, create_lagged_features
from data_pipeline import (
    compute_indicators, get_feature_groups,
    generate_fundamental_data, generate_sentiment_data,
    load_or_generate_price_data, add_multi_timeframe_features,
)
from config import LOOKBACK_WINDOW, LABEL_MAP, CURRENCY_PAIRS

app = Flask(__name__)

# Load saved models for every pair that has one

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
EVAL_DIR  = os.path.join(os.path.dirname(__file__), "evaluation")

_systems = {}

def _load_models():
    """Scan the models directory and load any available pair models."""
    for pair in CURRENCY_PAIRS:
        pair_dir = os.path.join(MODEL_DIR, pair)
        if os.path.isdir(pair_dir):
            try:
                nfx = NeuroFXForecaster()
                nfx.load_all(pair_dir)
                _systems[pair] = nfx
            except Exception:
                pass

    # Backward compatibility: root-level model files → EURUSD
    if "EURUSD" not in _systems:
        root_pkl = os.path.join(MODEL_DIR, "timeseries_model.pkl")
        if os.path.exists(root_pkl):
            try:
                nfx = NeuroFXForecaster()
                nfx.load_all(MODEL_DIR)
                _systems["EURUSD"] = nfx
            except Exception:
                pass

_load_models()


# Routes

@app.route("/api/health")
def health():
    return jsonify({"status": "ok",
                    "pairs_loaded": list(_systems.keys()),
                    "version": "2.0"})


@app.route("/api/pairs")
def pairs():
    info = []
    for pair in _systems:
        try:
            price = load_or_generate_price_data(pair=pair, data_dir="data/raw")
            info.append({"pair": pair,
                         "current_price": float(price["close"].iloc[-1]),
                         "model_loaded": True})
        except Exception:
            info.append({"pair": pair, "model_loaded": True})
    return jsonify({"pairs": info})


@app.route("/api/models/info")
def model_info():
    return jsonify({
        "models": [
            {"name": "Time Series",   "type": "MLP + Lagged Features",
             "description": "Multi-timeframe technical indicators"},
            {"name": "Fundamental",   "type": "Gradient Boosting",
             "description": "Macroeconomic data from FRED"},
            {"name": "Sentiment",     "type": "MLP",
             "description": "Retail & institutional positioning (COT)"},
            {"name": "Ensemble",      "type": "Gradient Boosting Stacking",
             "description": "Fuses sub-model probability outputs"},
        ],
        "currency_pairs": list(_systems.keys()),
        "timeframes": ["Daily", "Weekly (derived)", "Monthly (derived)"],
        "classes": {"-1": "Down", "0": "Neutral", "1": "Up"},
    })


@app.route("/api/predict/demo")
def predict_demo():
    pair = request.args.get("pair", "EURUSD")
    nfx  = _systems.get(pair)
    if nfx is None:
        return jsonify({"error": f"No model for {pair}",
                        "available": list(_systems.keys())}), 404

    try:
        from price_action import add_price_action_features
        from data_pipeline import _add_temporal_encoding

        price = load_or_generate_price_data(pair=pair, data_dir="data/raw").tail(500)
        tech  = compute_indicators(price)
        tech  = add_multi_timeframe_features(tech)
        tech  = _add_temporal_encoding(tech)
        tech  = add_price_action_features(tech)

        tc, fc, sc = get_feature_groups()
        tc = [c for c in tc if c in tech.columns]

        lagged = create_lagged_features(tech, tc, LOOKBACK_WINDOW)
        full   = tech.join(lagged).iloc[LOOKBACK_WINDOW:].fillna(0)
        if full.empty:
            return jsonify({"error": "Not enough data to form prediction"}), 400

        X_tech = full[lagged.columns.tolist()].iloc[[-1]].values

        start_date = str(price.index[0].date())
        end_date   = str(price.index[-1].date())
        fund = generate_fundamental_data(start_date, end_date, pair)
        sent = generate_sentiment_data(start_date, end_date, pair)

        X_fund = fund[fc].iloc[[-1]].values
        X_sent = sent[sc].iloc[[-1]].values

        tp = nfx.ts_model.predict_proba(X_tech)
        fp = nfx.fund_model.predict_proba(X_fund)
        sp = nfx.sent_model.predict_proba(X_sent)

        meta = nfx.ensemble.create_meta_features(tp, fp, sp)
        pred, conf, proba = nfx.ensemble.predict_with_confidence(meta)
        classes = nfx.ensemble.model.classes_

        recent = price.tail(30)
        history = [{"date": str(d.date()), "open": float(r["open"]),
                    "high": float(r["high"]), "low": float(r["low"]),
                    "close": float(r["close"])}
                   for d, r in recent.iterrows()]

        return jsonify({
            "pair": pair,
            "prediction": LABEL_MAP.get(int(pred[0]), str(pred[0])),
            "prediction_value": int(pred[0]),
            "confidence": float(conf[0]),
            "probabilities": {LABEL_MAP.get(int(c), str(c)): float(p)
                              for c, p in zip(classes, proba[0])},
            "sub_model_outputs": {
                "technical":   {LABEL_MAP.get(int(c)): float(p) for c, p in zip(classes, tp[0])},
                "fundamental": {LABEL_MAP.get(int(c)): float(p) for c, p in zip(classes, fp[0])},
                "sentiment":   {LABEL_MAP.get(int(c)): float(p) for c, p in zip(classes, sp[0])},
            },
            "price_history": history,
            "current_price": float(recent["close"].iloc[-1]),
            "timestamp": str(recent.index[-1].date()),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict/all")
def predict_all():
    results = []
    for pair in _systems:
        try:
            with app.test_request_context(f"/api/predict/demo?pair={pair}"):
                resp = predict_demo()
                if not isinstance(resp, tuple):
                    d = resp.get_json()
                    results.append({"pair": d["pair"],
                                    "prediction": d["prediction"],
                                    "confidence": d["confidence"],
                                    "current_price": d.get("current_price")})
        except Exception:
            pass
    return jsonify({"predictions": results})


@app.route("/api/metrics")
def metrics():
    pair = request.args.get("pair", "EURUSD")
    for candidate in (os.path.join(EVAL_DIR, "results.json"),
                      os.path.join(EVAL_DIR, pair, "results.json")):
        if os.path.exists(candidate):
            with open(candidate) as fh:
                return jsonify(json.load(fh))
    return jsonify({"error": "No metrics found - run training first"}), 404


@app.route("/api/metrics/all")
def metrics_all():
    path = os.path.join(EVAL_DIR, "all_pairs_results.json")
    if os.path.exists(path):
        with open(path) as fh:
            return jsonify(json.load(fh))
    return jsonify({"error": "Run train_all_pairs.py first"}), 404


@app.route("/api/feature-importance")
def feature_importance():
    pair = request.args.get("pair", "EURUSD")
    nfx  = _systems.get(pair)
    if nfx is None:
        return jsonify({"error": f"No model for {pair}"}), 404
    imp = nfx.fund_model.get_feature_importance()
    ranked = dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))
    return jsonify({"pair": pair, "feature_importance": ranked})


# CORS for Flutter

@app.after_request
def _cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


if __name__ == "__main__":
    print("\n  NeuroFX API - http://localhost:5000")
    print("  Loaded:", list(_systems.keys()))
    app.run(host="0.0.0.0", port=5000, debug=True)
