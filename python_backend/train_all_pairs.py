"""
NeuroFX - Multi-Pair Training
Prashant Kumar, Swansea University (2249164)

Trains independent NeuroFX models for every configured currency pair
and produces a cross-pair comparison report with charts.

Usage:  python train_all_pairs.py
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from config import CURRENCY_PAIRS, LOOKBACK_WINDOW
from data_pipeline import build_complete_dataset, get_feature_groups
from models_architecture import (
    TimeSeriesModel, FundamentalModel, SentimentModel,
    EnsembleMetaModel, NeuroFXForecaster, create_lagged_features,
)
from train_evaluate import (
    temporal_train_val_test_split, balance_classes,
    prepare_sub_model_data, compute_financial_metrics,
)


def train_single_pair(pair, data_dir="data", models_dir="models", eval_dir="evaluation"):
    """Full train→evaluate cycle for one currency pair."""
    pair_models = os.path.join(models_dir, pair)
    pair_eval   = os.path.join(eval_dir, pair)
    os.makedirs(pair_models, exist_ok=True)
    os.makedirs(pair_eval, exist_ok=True)

    df = build_complete_dataset(pair=pair, data_dir=data_dir)
    if len(df) < 500:
        print(f"  Skipping {pair} - only {len(df)} rows available")
        return None

    tc, fc, sc = get_feature_groups()
    tc = [c for c in tc if c in df.columns]
    fc = [c for c in fc if c in df.columns]
    sc = [c for c in sc if c in df.columns]

    train_df, _, test_df = temporal_train_val_test_split(df)

    lk = LOOKBACK_WINDOW
    Xt_tr, Xf_tr, Xs_tr, y_tr, idx_tr, lag_names = \
        prepare_sub_model_data(train_df, tc, fc, sc, lk)
    Xt_te, Xf_te, Xs_te, y_te, idx_te, _ = \
        prepare_sub_model_data(test_df, tc, fc, sc, lk)

    if len(y_tr) < 100 or len(y_te) < 50:
        print(f"  Skipping {pair} - insufficient samples after feature prep")
        return None

    Xt_b, yb = balance_classes(Xt_tr, y_tr)
    Xf_b, _  = balance_classes(Xf_tr, y_tr)
    Xs_b, _  = balance_classes(Xs_tr, y_tr)

    ts = TimeSeriesModel(lookback=lk)
    ts.feature_cols = tc; ts.lagged_feature_names = lag_names
    ts.fit(Xt_b, yb)

    fm = FundamentalModel(); fm.feature_cols = fc; fm.fit(Xf_b, yb)
    sm = SentimentModel();   sm.feature_cols = sc; sm.fit(Xs_b, yb)

    ens = EnsembleMetaModel()
    meta_tr = ens.create_meta_features(
        ts.predict_proba(Xt_tr), fm.predict_proba(Xf_tr), sm.predict_proba(Xs_tr))
    mb, ymb = balance_classes(meta_tr, y_tr)
    ens.fit(mb, ymb)

    meta_te = ens.create_meta_features(
        ts.predict_proba(Xt_te), fm.predict_proba(Xf_te), sm.predict_proba(Xs_te))
    ens_pred, _, _ = ens.predict_with_confidence(meta_te)

    # Baseline
    X_all_tr = np.hstack([Xt_tr, Xf_tr, Xs_tr])
    X_all_te = np.hstack([Xt_te, Xf_te, Xs_te])
    Xall_b, yall_b = balance_classes(X_all_tr, y_tr)
    sc_rf = StandardScaler()
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(sc_rf.fit_transform(Xall_b), yall_b)
    rf_pred = rf.predict(sc_rf.transform(X_all_te))

    test_rets = test_df.loc[idx_te, "returns"].values

    result = {
        "pair": pair,
        "ensemble_accuracy": float(accuracy_score(y_te, ens_pred)),
        "ensemble_f1":       float(f1_score(y_te, ens_pred, average="weighted")),
        "rf_accuracy":       float(accuracy_score(y_te, rf_pred)),
        "rf_f1":             float(f1_score(y_te, rf_pred, average="weighted")),
        "financial":         compute_financial_metrics(ens_pred, test_rets),
        "rf_financial":      compute_financial_metrics(rf_pred, test_rets),
        "buyhold_financial": compute_financial_metrics(np.ones(len(test_rets)), test_rets),
    }

    print(f"  {pair}  acc={result['ensemble_accuracy']:.4f}  "
          f"ret={result['financial']['cumulative_return']*100:+.2f}%  "
          f"bh={result['buyhold_financial']['cumulative_return']*100:+.2f}%")

    nfx = NeuroFXForecaster()
    nfx.ts_model, nfx.fund_model = ts, fm
    nfx.sent_model, nfx.ensemble = sm, ens
    nfx.is_trained = True
    nfx.save_all(pair_models)

    with open(os.path.join(pair_eval, "results.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=float)
    return result


#  Cross-pair report

def _cross_pair_report(all_results, eval_dir="evaluation"):
    os.makedirs(eval_dir, exist_ok=True)
    results = [r for r in all_results if r is not None]
    if not results:
        return

    pairs = [r["pair"] for r in results]
    ens_acc = [r["ensemble_accuracy"] for r in results]
    rf_acc  = [r["rf_accuracy"] for r in results]

    print(f"\n{'='*70}")
    print("  NeuroFX - Multi-Pair Summary")
    print(f"{'='*70}")
    print(f"  {'Pair':<10}{'Acc':>8}{'F1':>8}{'Return':>10}{'Sharpe':>10}{'B&H':>10}")
    for r in results:
        f = r["financial"]; bh = r["buyhold_financial"]
        print(f"  {r['pair']:<10}{r['ensemble_accuracy']:>8.4f}{r['ensemble_f1']:>8.4f}"
              f"{f['cumulative_return']*100:>+9.2f}%{f['sharpe_ratio']:>10.3f}"
              f"{bh['cumulative_return']*100:>+9.2f}%")

    # Accuracy chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(pairs)); w = 0.35
    ax.bar(x - w/2, ens_acc, w, label="NeuroFX", color="#2196F3")
    ax.bar(x + w/2, rf_acc,  w, label="RF Baseline", color="#9E9E9E")
    ax.axhline(1/3, color="red", ls="--", alpha=.5, label="Random (33%)")
    ax.set_xticks(x); ax.set_xticklabels(pairs)
    ax.set_title("NeuroFX - Accuracy Across Currency Pairs"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{eval_dir}/multi_pair_accuracy.png", dpi=150); plt.close()

    # Returns chart
    fig, ax = plt.subplots(figsize=(12, 6))
    ens_ret = [r["financial"]["cumulative_return"]*100 for r in results]
    bh_ret  = [r["buyhold_financial"]["cumulative_return"]*100 for r in results]
    rf_ret  = [r["rf_financial"]["cumulative_return"]*100 for r in results]
    w2 = 0.25
    ax.bar(x - w2, ens_ret, w2, label="NeuroFX", color="#2196F3")
    ax.bar(x,      rf_ret,  w2, label="Random Forest", color="#FF9800")
    ax.bar(x + w2, bh_ret,  w2, label="Buy & Hold", color="#9E9E9E")
    ax.axhline(0, color="k", lw=.5)
    ax.set_xticks(x); ax.set_xticklabels(pairs)
    ax.set_title("NeuroFX - Returns Across Pairs"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{eval_dir}/multi_pair_returns.png", dpi=150); plt.close()

    # Heatmap
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = []
    for r in results:
        f = r["financial"]
        rows.append([r["ensemble_accuracy"], r["ensemble_f1"],
                     f["cumulative_return"], f["sharpe_ratio"],
                     f["win_rate"], f["max_drawdown"]])
    hdf = pd.DataFrame(rows, index=pairs,
                       columns=["Accuracy","F1","Return","Sharpe","Win%","MaxDD"])
    sns.heatmap(hdf, annot=True, fmt=".3f", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("NeuroFX - Performance Heatmap")
    plt.tight_layout(); plt.savefig(f"{eval_dir}/multi_pair_heatmap.png", dpi=150); plt.close()

    with open(f"{eval_dir}/all_pairs_results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)


#  Entry point

def main():
    print("=" * 60)
    print("  NeuroFX - Multi-Pair Training")
    print("=" * 60)

    # Phase 1: full evaluation on the primary pair
    from train_evaluate import main as primary_train
    primary_train()

    # Phase 2: train all pairs (including re-running primary for its per-pair model)
    all_results = [train_single_pair(p) for p in CURRENCY_PAIRS]
    _cross_pair_report(all_results)

    n_ok = sum(1 for r in all_results if r is not None)
    print(f"\n  Done - {n_ok}/{len(CURRENCY_PAIRS)} pairs trained successfully.")


if __name__ == "__main__":
    main()
