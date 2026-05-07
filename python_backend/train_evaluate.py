"""
NeuroFX - Training & Evaluation Pipeline
Prashant Kumar, Swansea University (2249164)

Orchestrates the full train → validate → test → backtest workflow
for the primary currency pair (EURUSD).

Key steps
    1. Chronological train / validation / test split
    2. Class balancing via random oversampling
    3. Independent training of all three sub-models
    4. Stacking ensemble trained on sub-model probability outputs
    5. Baseline comparison (Random Forest, single MLP)
    6. Walk-forward cross-validation
    7. Classification metrics + financial backtesting + chart generation
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils import resample

from config import LOOKBACK_WINDOW, WALK_FORWARD_FOLDS
from data_pipeline import build_complete_dataset, get_feature_groups
from models_architecture import (
    TimeSeriesModel, FundamentalModel, SentimentModel,
    EnsembleMetaModel, NeuroFXForecaster, create_lagged_features,
)

# Keep backward-compat alias
HybridForexForecaster = NeuroFXForecaster


#  Data splitting

def temporal_train_val_test_split(df, train_ratio=0.70, val_ratio=0.15):
    """Chronological three-way split (no shuffling)."""
    n = len(df)
    t_end = int(n * train_ratio)
    v_end = int(n * (train_ratio + val_ratio))
    train, val, test = df.iloc[:t_end], df.iloc[t_end:v_end], df.iloc[v_end:]
    print(f"  Train: {len(train)} ({train.index[0].date()} -> {train.index[-1].date()})")
    print(f"  Val:   {len(val)}  ({val.index[0].date()} -> {val.index[-1].date()})")
    print(f"  Test:  {len(test)} ({test.index[0].date()} -> {test.index[-1].date()})")
    return train, val, test


def balance_classes(X, y):
    """Oversample minority classes to match the majority count."""
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    parts_X, parts_y = [], []
    for cls in classes:
        mask = (y == cls)
        Xc, yc = X[mask], y[mask]
        if len(yc) < target:
            Xc, yc = resample(Xc, yc, replace=True,
                              n_samples=target, random_state=42)
        parts_X.append(Xc)
        parts_y.append(yc)
    X_out = np.vstack(parts_X)
    y_out = np.concatenate(parts_y)
    order = np.random.RandomState(42).permutation(len(y_out))
    return X_out[order], y_out[order]


#  Feature preparation

def prepare_sub_model_data(df, tech_cols, fund_cols, sent_cols, lookback=10):
    """Build feature matrices for the three sub-models."""
    lagged = create_lagged_features(df, tech_cols, lookback)
    lag_names = lagged.columns.tolist()

    merged = df.join(lagged).iloc[lookback:].fillna(0)
    X_tech = merged[lag_names].values
    X_fund = merged[fund_cols].values
    X_sent = merged[sent_cols].values
    y      = merged["label"].values
    return X_tech, X_fund, X_sent, y, merged.index, lag_names


#  Walk-forward validation

def walk_forward_split(df, n_folds=5):
    """Expanding-window splits that respect temporal ordering."""
    n = len(df)
    fold_sz = n // (n_folds + 1)
    splits = []
    for i in range(n_folds):
        t_end = fold_sz * (i + 1)
        v_end = t_end + int(fold_sz * 0.5)
        te_end = min(t_end + fold_sz, n)
        if te_end > n or v_end >= te_end:
            break
        splits.append({"fold": i + 1,
                       "train": (0, t_end),
                       "val":   (t_end, v_end),
                       "test":  (v_end, te_end)})
    return splits


#  Financial back-testing metrics

def compute_financial_metrics(positions, actual_returns, rf_rate=0.02):
    """Strategy: go long on +1, short on −1, flat on 0."""
    strat = positions * actual_returns
    strat = strat[~np.isnan(strat)]
    if len(strat) == 0:
        return {k: 0.0 for k in ("cumulative_return", "annualized_return",
                                  "sharpe_ratio", "max_drawdown",
                                  "win_rate", "profit_factor")}

    cum_ret = np.prod(1 + strat) - 1
    ann_ret = (1 + cum_ret) ** (252 / max(len(strat), 1)) - 1

    excess = strat - rf_rate / 252
    sharpe = np.sqrt(252) * excess.mean() / (strat.std() + 1e-10)

    equity = np.cumprod(1 + strat)
    peak   = np.maximum.accumulate(equity)
    max_dd = float(np.abs((equity - peak) / peak).max())

    active = strat[strat != 0]
    win_r  = float(np.mean(active > 0)) if len(active) else 0.0
    gross_p = float(active[active > 0].sum()) if np.any(active > 0) else 0.0
    gross_l = float(np.abs(active[active < 0].sum())) if np.any(active < 0) else 1e-10

    return {
        "cumulative_return": float(cum_ret),
        "annualized_return": float(ann_ret),
        "sharpe_ratio":      float(sharpe),
        "max_drawdown":      max_dd,
        "win_rate":          win_r,
        "profit_factor":     gross_p / gross_l,
    }

#  Main training routine
def train_hybrid_system(df, save_dir="models", eval_dir="evaluation"):
    """Train the full NeuroFX pipeline and evaluate on held-out test data."""
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("  NeuroFX - Training")
    print(f"{'='*60}")

    tech_cols, fund_cols, sent_cols = get_feature_groups()
    tech_cols = [c for c in tech_cols if c in df.columns]
    fund_cols = [c for c in fund_cols if c in df.columns]
    sent_cols = [c for c in sent_cols if c in df.columns]
    print(f"\n  Features: {len(tech_cols)} tech, {len(fund_cols)} fund, {len(sent_cols)} sent")

    # Split
    train_df, val_df, test_df = temporal_train_val_test_split(df)

    # Prepare matrices
    lk = LOOKBACK_WINDOW
    Xt_tr, Xf_tr, Xs_tr, y_tr, idx_tr, lag_names = \
        prepare_sub_model_data(train_df, tech_cols, fund_cols, sent_cols, lk)
    Xt_va, Xf_va, Xs_va, y_va, idx_va, _ = \
        prepare_sub_model_data(val_df, tech_cols, fund_cols, sent_cols, lk)
    Xt_te, Xf_te, Xs_te, y_te, idx_te, _ = \
        prepare_sub_model_data(test_df, tech_cols, fund_cols, sent_cols, lk)

    # Balance training set
    Xt_b, yb = balance_classes(Xt_tr, y_tr)
    Xf_b, _  = balance_classes(Xf_tr, y_tr)
    Xs_b, _  = balance_classes(Xs_tr, y_tr)

    # --- Sub-model training ---
    ts = TimeSeriesModel(lookback=lk)
    ts.feature_cols = tech_cols
    ts.lagged_feature_names = lag_names
    ts.fit(Xt_b, yb)
    print(f"  Time Series   - val acc {accuracy_score(y_va, ts.predict(Xt_va)):.4f}")

    fm = FundamentalModel()
    fm.feature_cols = fund_cols
    fm.fit(Xf_b, yb)
    print(f"  Fundamental   - val acc {accuracy_score(y_va, fm.predict(Xf_va)):.4f}")

    sm = SentimentModel()
    sm.feature_cols = sent_cols
    sm.fit(Xs_b, yb)
    print(f"  Sentiment     - val acc {accuracy_score(y_va, sm.predict(Xs_va)):.4f}")

    # --- Ensemble ---
    ens = EnsembleMetaModel()
    meta_tr = ens.create_meta_features(ts.predict_proba(Xt_tr),
                                       fm.predict_proba(Xf_tr),
                                       sm.predict_proba(Xs_tr))
    meta_b, ymb = balance_classes(meta_tr, y_tr)
    ens.fit(meta_b, ymb)
    meta_va = ens.create_meta_features(ts.predict_proba(Xt_va),
                                       fm.predict_proba(Xf_va),
                                       sm.predict_proba(Xs_va))
    print(f"  Ensemble      - val acc {accuracy_score(y_va, ens.predict(meta_va)):.4f}")

    # --- Baselines ---
    X_all_tr = np.hstack([Xt_tr, Xf_tr, Xs_tr])
    X_all_te = np.hstack([Xt_te, Xf_te, Xs_te])
    Xall_b, yall_b = balance_classes(X_all_tr, y_tr)

    sc_rf = StandardScaler()
    rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                min_samples_split=10, random_state=42, n_jobs=-1)
    rf.fit(sc_rf.fit_transform(Xall_b), yall_b)
    rf_pred = rf.predict(sc_rf.transform(X_all_te))

    sc_mlp = StandardScaler()
    mlp = MLPClassifier(hidden_layer_sizes=(256, 128, 64),
                        max_iter=500, early_stopping=True, random_state=42)
    mlp.fit(sc_mlp.fit_transform(Xall_b), yall_b)
    mlp_pred = mlp.predict(sc_mlp.transform(X_all_te))

    # --- Test evaluation ---
    meta_te = ens.create_meta_features(ts.predict_proba(Xt_te),
                                       fm.predict_proba(Xf_te),
                                       sm.predict_proba(Xs_te))
    ens_pred, ens_conf, _ = ens.predict_with_confidence(meta_te)

    model_names = ["Time Series", "Fundamental", "Sentiment",
                   "Ensemble (NeuroFX)", "Random Forest (Baseline)", "Single MLP (Baseline)"]
    preds = [ts.predict(Xt_te), fm.predict(Xf_te), sm.predict(Xs_te),
             ens_pred, rf_pred, mlp_pred]

    results = {}
    print(f"\n{'='*60}\n  Test-set results\n{'='*60}")
    for name, pred in zip(model_names, preds):
        acc  = accuracy_score(y_te, pred)
        f1   = f1_score(y_te, pred, average="weighted")
        prec = precision_score(y_te, pred, average="weighted", zero_division=0)
        rec  = recall_score(y_te, pred, average="weighted", zero_division=0)
        results[name] = {"accuracy": acc, "f1_score": f1,
                         "precision": prec, "recall": rec}
        print(f"  {name:<28} acc={acc:.4f}  f1={f1:.4f}")

    print("\n" + classification_report(
        y_te, ens_pred,
        target_names=["Down", "Neutral", "Up"],
        labels=[-1, 0, 1], zero_division=0))

    # --- Financial back-test ---
    test_rets = test_df.loc[idx_te, "returns"].values
    fin = {}
    for name, pred in zip(model_names, preds):
        fin[name] = compute_financial_metrics(pred, test_rets)
    fin["Buy & Hold"] = compute_financial_metrics(np.ones(len(test_rets)), test_rets)

    print(f"{'='*60}\n  Financial back-test\n{'='*60}")
    for tag in ["Ensemble (NeuroFX)", "Random Forest (Baseline)",
                "Single MLP (Baseline)", "Buy & Hold"]:
        m = fin[tag]
        print(f"  {tag:<28} ret={m['cumulative_return']*100:+.2f}%  "
              f"sharpe={m['sharpe_ratio']:.3f}  dd={m['max_drawdown']*100:.2f}%")

    results["financial"] = fin["Ensemble (NeuroFX)"]
    results["financial_comparison"] = fin

    # --- Save models ---
    system = NeuroFXForecaster()
    system.ts_model, system.fund_model = ts, fm
    system.sent_model, system.ensemble  = sm, ens
    system.is_trained = True
    system.save_all(save_dir)

    # --- Plots ---
    _generate_plots(y_te, preds, model_names, ens_conf,
                    test_rets, ens_pred, idx_te, eval_dir, results, fin, fm)

    # --- Persist JSON ---
    _save_results_json(results, eval_dir)
    return system, results

#  Walk-forward validation

def run_walk_forward_validation(df, n_folds=WALK_FORWARD_FOLDS, eval_dir="evaluation"):
    """Re-train on expanding windows and test on future data each fold."""
    print(f"\n{'='*60}\n  Walk-forward validation ({n_folds} folds)\n{'='*60}")

    tc, fc, sc = get_feature_groups()
    tc = [c for c in tc if c in df.columns]
    fc = [c for c in fc if c in df.columns]
    sc = [c for c in sc if c in df.columns]

    records = []
    for sp in walk_forward_split(df, n_folds):
        fold = sp["fold"]
        tr = df.iloc[sp["train"][0]:sp["train"][1]]
        va = df.iloc[sp["val"][0]:sp["val"][1]]
        te = df.iloc[sp["test"][0]:sp["test"][1]]

        Xt, Xf, Xs, yt, _, _ = prepare_sub_model_data(tr, tc, fc, sc)
        Xvt, Xvf, Xvs, yv, _, _ = prepare_sub_model_data(va, tc, fc, sc)
        Xtt, Xtf, Xts, yte, _, _ = prepare_sub_model_data(te, tc, fc, sc)
        if len(yt) < 50 or len(yv) < 10 or len(yte) < 10:
            continue

        Xtb, yb = balance_classes(Xt, yt)
        Xfb, _  = balance_classes(Xf, yt)
        Xsb, _  = balance_classes(Xs, yt)

        t = TimeSeriesModel();   t.fit(Xtb, yb)
        f = FundamentalModel();  f.fit(Xfb, yb)
        s = SentimentModel();    s.fit(Xsb, yb)

        e = EnsembleMetaModel()
        mtr = e.create_meta_features(t.predict_proba(Xt), f.predict_proba(Xf), s.predict_proba(Xs))
        mb, ymb = balance_classes(mtr, yt)
        e.fit(mb, ymb)

        mte = e.create_meta_features(t.predict_proba(Xtt), f.predict_proba(Xtf), s.predict_proba(Xts))
        p = e.predict(mte)
        acc = accuracy_score(yte, p)
        f1  = f1_score(yte, p, average="weighted")
        records.append({"fold": fold, "accuracy": acc, "f1_score": f1})
        print(f"  Fold {fold}: acc={acc:.4f}  f1={f1:.4f}")

    if records:
        rdf = pd.DataFrame(records)
        print(f"\n  Mean acc={rdf['accuracy'].mean():.4f} ± {rdf['accuracy'].std():.4f}")
        rdf.to_csv(os.path.join(eval_dir, "walk_forward_results.csv"), index=False)
    return records


#  Visualisation helpers

def _generate_plots(y_true, preds_list, names, conf,
                    test_rets, ens_pred, dates, out, results,
                    fin=None, fund_model=None):
    os.makedirs(out, exist_ok=True)

    # 1 - model comparison bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    mr = {n: results[n] for n in names if n in results}
    labels = list(mr.keys())
    accs = [mr[n]["accuracy"] for n in labels]
    f1s  = [mr[n]["f1_score"] for n in labels]
    x = np.arange(len(labels)); w = 0.35
    ax.bar(x - w/2, accs, w, label="Accuracy",  color=["#2196F3"]*4+["#9E9E9E"]*2)
    ax.bar(x + w/2, f1s,  w, label="F1-Score", color=["#FF9800"]*4+["#BDBDBD"]*2)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Score"); ax.set_title("NeuroFX - Model Comparison")
    ax.axhline(1/3, color="red", ls="--", alpha=.5)
    ax.legend(); ax.set_ylim(0, .8)
    plt.tight_layout(); plt.savefig(f"{out}/model_comparison.png", dpi=150); plt.close()

    # 2 - confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_true, ens_pred, labels=[-1, 0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Down","Neutral","Up"],
                yticklabels=["Down","Neutral","Up"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("NeuroFX Ensemble - Confusion Matrix")
    plt.tight_layout(); plt.savefig(f"{out}/confusion_matrix.png", dpi=150); plt.close()

    # 3 - cumulative returns
    fig, ax = plt.subplots(figsize=(12, 6))
    cum_e = np.cumprod(1 + ens_pred * test_rets)
    cum_b = np.cumprod(1 + test_rets)
    ax.plot(dates, cum_e, label="NeuroFX Ensemble", color="#2196F3", lw=2)
    ax.plot(dates, cum_b, label="Buy & Hold", color="#999", lw=1.5, ls="--")
    if len(preds_list) > 4:
        ax.plot(dates, np.cumprod(1 + preds_list[4]*test_rets),
                label="Random Forest", color="#FF9800", lw=1.5, ls="-.")
        ax.plot(dates, np.cumprod(1 + preds_list[5]*test_rets),
                label="Single MLP", color="#9C27B0", lw=1.5, ls=":")
    ax.axhline(1.0, color="k", ls=":", alpha=.3)
    ax.set_xlabel("Date"); ax.set_ylabel("Cumulative Return")
    ax.set_title("NeuroFX - Cumulative Returns"); ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{out}/cumulative_returns.png", dpi=150); plt.close()

    # 4 - drawdown
    fig, ax = plt.subplots(figsize=(12, 4))
    peak = np.maximum.accumulate(cum_e)
    dd = (cum_e - peak) / peak
    ax.fill_between(dates, dd, 0, color="#FF5252", alpha=.4)
    ax.set_xlabel("Date"); ax.set_ylabel("Drawdown")
    ax.set_title("NeuroFX - Strategy Drawdown"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{out}/drawdown.png", dpi=150); plt.close()

    # 5 - confidence distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    for lbl, clr, nm in [(-1,"#FF5252","Down"),(0,"#FFC107","Neutral"),(1,"#4CAF50","Up")]:
        m = (ens_pred == lbl)
        if m.any(): ax.hist(conf[m], bins=20, alpha=.6, color=clr, label=nm)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Count")
    ax.set_title("Prediction Confidence by Class"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{out}/confidence_distribution.png", dpi=150); plt.close()

    # 6 - feature importance
    if fund_model and hasattr(fund_model, "get_feature_importance"):
        fig, ax = plt.subplots(figsize=(10, 6))
        imp = fund_model.get_feature_importance()
        ordered = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)
        nms = [k.replace("_", " ").title() for k, _ in ordered]
        vals = [v for _, v in ordered]
        ax.barh(range(len(nms)), vals, color="#FF9800")
        ax.set_yticks(range(len(nms))); ax.set_yticklabels(nms, fontsize=9)
        ax.set_xlabel("Importance"); ax.set_title("Fundamental Model - Feature Importance")
        ax.invert_yaxis()
        plt.tight_layout(); plt.savefig(f"{out}/feature_importance.png", dpi=150); plt.close()

    # 7 - financial comparison table
    if fin:
        fig, ax = plt.subplots(figsize=(12, 4)); ax.axis("off")
        rows = []
        for tag in ["Ensemble (NeuroFX)", "Random Forest (Baseline)",
                    "Single MLP (Baseline)", "Buy & Hold"]:
            m = fin.get(tag, {})
            rows.append([tag,
                         f"{m.get('cumulative_return',0)*100:.2f}%",
                         f"{m.get('sharpe_ratio',0):.3f}",
                         f"{m.get('max_drawdown',0)*100:.2f}%",
                         f"{m.get('win_rate',0)*100:.1f}%",
                         f"{m.get('profit_factor',0):.3f}"])
        tbl = ax.table(cellText=rows,
                       colLabels=["Model","Return","Sharpe","Max DD","Win %","Profit F."],
                       cellLoc="center", loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.5)
        for j in range(6):
            tbl[0, j].set_facecolor("#2196F3")
            tbl[0, j].set_text_props(color="white", fontweight="bold")
        ax.set_title("NeuroFX - Financial Performance", fontsize=14, pad=20)
        plt.tight_layout(); plt.savefig(f"{out}/financial_comparison.png", dpi=150); plt.close()


def _save_results_json(results, eval_dir):
    """Serialise results dict, converting numpy types to plain floats."""
    clean = {}
    for k, v in results.items():
        if isinstance(v, dict):
            clean[k] = {}
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    clean[k][kk] = {kkk: float(vvv) if isinstance(vvv, (np.floating, float)) else vvv
                                    for kkk, vvv in vv.items()}
                else:
                    clean[k][kk] = float(vv) if isinstance(vv, (np.floating, float)) else vv
        else:
            clean[k] = v
    with open(os.path.join(eval_dir, "results.json"), "w") as fh:
        json.dump(clean, fh, indent=2)


#  CLI entry point

def main():
    print("=" * 60)
    print("  NeuroFX - Hybrid Forex Forecasting System")
    print("=" * 60)

    df = build_complete_dataset(pair="EURUSD", data_dir="data")
    system, results = train_hybrid_system(df)
    run_walk_forward_validation(df)

    print(f"\n  Training complete. Outputs in models/ and evaluation/")
    return system, results


if __name__ == "__main__":
    main()
