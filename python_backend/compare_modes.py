"""
NeuroFX - Binary vs Three-Class Comparison
Prashant Kumar, Swansea University (2249164)

Trains the hybrid pipeline in two labelling modes and compares them:

    • 3-class  (Up / Neutral / Down)   - includes a "don't trade" zone
    • Binary   (Up / Down)             - every bar gets a directional call

Also tests confidence thresholds: the system only trades when its
predicted probability exceeds a given cut-off, staying flat otherwise.

Usage:  python compare_modes.py
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

from config import LOOKBACK_WINDOW
from data_pipeline import build_complete_dataset, get_feature_groups
from models_architecture import (
    TimeSeriesModel, FundamentalModel, SentimentModel,
    EnsembleMetaModel, create_lagged_features,
)
from train_evaluate import (
    temporal_train_val_test_split, balance_classes,
    compute_financial_metrics,
)


def _prepare(df, tech_cols, fund_cols, sent_cols, lookback):
    """Build feature matrices and return both label variants."""
    lagged = create_lagged_features(df, tech_cols, lookback)
    lag_names = lagged.columns.tolist()
    merged = df.join(lagged).iloc[lookback:].fillna(0)

    y_3c  = merged["label"].values
    y_bin = merged["label_binary"].values if "label_binary" in merged.columns \
            else (y_3c > 0).astype(int)

    return (merged[lag_names].values,
            merged[fund_cols].values,
            merged[sent_cols].values,
            y_3c, y_bin, merged.index, lag_names)


def _train_and_test(Xt_tr, Xf_tr, Xs_tr, y_tr,
                    Xt_te, Xf_te, Xs_te, y_te,
                    test_rets, label):
    """Train the full pipeline and compute metrics including confidence sweep."""
    Xt_b, yb = balance_classes(Xt_tr, y_tr)
    Xf_b, _  = balance_classes(Xf_tr, y_tr)
    Xs_b, _  = balance_classes(Xs_tr, y_tr)

    ts = TimeSeriesModel();   ts.fit(Xt_b, yb)
    fm = FundamentalModel();  fm.fit(Xf_b, yb)
    sm = SentimentModel();    sm.fit(Xs_b, yb)

    ens = EnsembleMetaModel()
    meta_tr = ens.create_meta_features(
        ts.predict_proba(Xt_tr), fm.predict_proba(Xf_tr), sm.predict_proba(Xs_tr))
    mb, ymb = balance_classes(meta_tr, y_tr)
    ens.fit(mb, ymb)

    meta_te = ens.create_meta_features(
        ts.predict_proba(Xt_te), fm.predict_proba(Xf_te), sm.predict_proba(Xs_te))
    pred, conf, _ = ens.predict_with_confidence(meta_te)

    # Map predictions to trading positions
    if len(np.unique(y_te)) == 2:
        positions = np.where(pred == 1, 1, -1)
    else:
        positions = pred

    fin = compute_financial_metrics(positions, test_rets)

    # Confidence-threshold sweep
    thresholds = {}
    for t in (0.0, 0.4, 0.5, 0.6):
        mask = conf >= t
        if mask.sum() < 10:
            continue
        pos_t = positions.copy()
        pos_t[~mask] = 0
        fin_t = compute_financial_metrics(pos_t, test_rets)
        fin_t["trades_pct"] = float(mask.mean())
        thresholds[f">={t:.0%}"] = fin_t

    return {
        "mode": label,
        "accuracy":  float(accuracy_score(y_te, pred)),
        "f1_score":  float(f1_score(y_te, pred, average="weighted")),
        "financial": fin,
        "confidence_thresholds": thresholds,
    }


def main():
    print("=" * 60)
    print("  NeuroFX - Binary vs 3-Class Comparison")
    print("=" * 60)

    out = "evaluation"
    os.makedirs(out, exist_ok=True)

    df = build_complete_dataset(pair="EURUSD", data_dir="data")

    tc, fc, sc = get_feature_groups()
    tc = [c for c in tc if c in df.columns]
    fc = [c for c in fc if c in df.columns]
    sc = [c for c in sc if c in df.columns]

    train_df, _, test_df = temporal_train_val_test_split(df)

    lk = LOOKBACK_WINDOW
    Xt_tr, Xf_tr, Xs_tr, y3_tr, yb_tr, idx_tr, _ = _prepare(train_df, tc, fc, sc, lk)
    Xt_te, Xf_te, Xs_te, y3_te, yb_te, idx_te, _ = _prepare(test_df,  tc, fc, sc, lk)
    test_rets = test_df.loc[idx_te, "returns"].values

    # Train both modes
    r3 = _train_and_test(Xt_tr, Xf_tr, Xs_tr, y3_tr,
                         Xt_te, Xf_te, Xs_te, y3_te, test_rets, "3-class")
    rb = _train_and_test(Xt_tr, Xf_tr, Xs_tr, yb_tr,
                         Xt_te, Xf_te, Xs_te, yb_te, test_rets, "binary")

    # Summary
    print(f"\n  {'Metric':<22}{'3-Class':>12}{'Binary':>12}")
    print(f"  {'─'*46}")
    for tag, key in [("Accuracy","accuracy"),("F1","f1_score")]:
        print(f"  {tag:<22}{r3[key]:>12.4f}{rb[key]:>12.4f}")
    for tag, key in [("Return","cumulative_return"),("Sharpe","sharpe_ratio"),
                     ("Max DD","max_drawdown"),("Win Rate","win_rate"),
                     ("Profit Factor","profit_factor")]:
        v3 = r3["financial"][key]; vb = rb["financial"][key]
        fmt = ".2%" if "return" in key or "drawdown" in key or "win" in key else ".3f"
        if "%" in fmt:
            print(f"  {tag:<22}{v3*100:>11.2f}%{vb*100:>11.2f}%")
        else:
            print(f"  {tag:<22}{v3:>12.3f}{vb:>12.3f}")

    # Confidence tables
    for label, res in [("3-class", r3), ("Binary", rb)]:
        print(f"\n  Confidence sweep ({label}):")
        for th, d in res["confidence_thresholds"].items():
            print(f"    {th:<8} ret={d['cumulative_return']*100:+.2f}%  "
                  f"sharpe={d['sharpe_ratio']:.3f}  trades={d['trades_pct']*100:.0f}%")

    # Comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    modes = ["3-Class", "Binary"]
    axes[0].bar(np.arange(2) - .175, [r3["accuracy"], rb["accuracy"]], .35,
                label="Accuracy", color="#2196F3")
    axes[0].bar(np.arange(2) + .175, [r3["f1_score"], rb["f1_score"]], .35,
                label="F1", color="#FF9800")
    axes[0].set_xticks([0,1]); axes[0].set_xticklabels(modes)
    axes[0].set_title("Classification"); axes[0].legend(); axes[0].set_ylim(0,.7)

    rets = [r3["financial"]["cumulative_return"]*100,
            rb["financial"]["cumulative_return"]*100]
    axes[1].bar(modes, rets, color=["#4CAF50" if r>0 else "#FF5252" for r in rets])
    axes[1].axhline(0, color="k", lw=.5); axes[1].set_title("Return (%)")

    ths = list(r3["confidence_thresholds"].keys())
    r3v = [r3["confidence_thresholds"][t]["cumulative_return"]*100 for t in ths]
    rbv = [rb["confidence_thresholds"][t]["cumulative_return"]*100 for t in ths]
    x = np.arange(len(ths))
    axes[2].bar(x - .175, r3v, .35, label="3-Class", color="#2196F3")
    axes[2].bar(x + .175, rbv, .35, label="Binary",  color="#FF9800")
    axes[2].set_xticks(x); axes[2].set_xticklabels(ths, rotation=45)
    axes[2].set_title("Return by Confidence Threshold"); axes[2].legend()
    axes[2].axhline(0, color="k", lw=.5)

    plt.tight_layout()
    plt.savefig(f"{out}/binary_vs_3class_comparison.png", dpi=150)
    plt.close()

    payload = {"3_class": {k: r3[k] for k in ("accuracy","f1_score","financial","confidence_thresholds")},
               "binary":  {k: rb[k] for k in ("accuracy","f1_score","financial","confidence_thresholds")}}
    with open(f"{out}/binary_vs_3class.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=float)

    print(f"\n  Chart → {out}/binary_vs_3class_comparison.png")


if __name__ == "__main__":
    main()
