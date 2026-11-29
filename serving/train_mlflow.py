"""
train_mlflow.py - retrain the Phase 1 champion locally, track it in MLflow, gate it, register it.

WHAT IT DOES
    T1  Download the credit card fraud data (OpenML 1597) and split it 70/15/15 exactly as Phase 1
        did (stratified, random_state 42), so validation and test are the same rows.
    T2  Train the champion configuration (all goods, fraud weight 35, the sweep's best
        hyperparameters) with 3 seeds. Each seed is a nested MLflow run with its own metrics.
    T3  Keep the representative seed (closest to the 3-seed mean test AUC-PR), as Phase 1 did.
        Fit Platt calibration and the 5:1 alert cutoff on validation; measure everything on test.
    T4  Log the model, its scoring settings, a parity sample and a chart to MLflow.
    T5  Release gate against the current champion in the MLflow Model Registry:
          - no champion yet: test AUC-PR must reach MIN_FIRST (0.70)
          - otherwise: lift of at least MIN_LIFT (0.005) AND a paired 95% bootstrap interval above 0
        Every candidate is registered as a new version with its metrics as tags; only a candidate
        that passes the gate gets the alias "champion".

HOW TO RUN (from the repo root, with the MLflow server running, see the lab doc Task 2)
    python serving/train_mlflow.py
    python serving/train_mlflow.py --seeds 1          # quicker: one seed
    Open http://127.0.0.1:5000 to see the runs and the registered model.

PHASE 1 -> PHASE 2
    Phase 1 ran each seed as a SageMaker training job and wrote results to CSV files.
    Here the same training runs locally in seconds to minutes, and MLflow keeps the record:
    parameters, metrics, artifacts and model versions, browsable in its UI.
"""
import argparse
import json
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")                    # draw charts into files: no screen needed
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------------------- settings
MODEL_NAME = "fraud-xgb"                  # the registered model's name in MLflow
EXPERIMENT = "fraud-xgb-phase2"           # the MLflow experiment that groups the runs
ALIAS = "champion"                        # the alias the serving side exports

# Phase 1's champion: full data, fraud weight 35, best of the 20-trial random search (validation AUC-PR 0.8402)
PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "eta": 0.05,
    "max_depth": 7,
    "min_child_weight": 1.2367,
    "subsample": 0.6718,
    "colsample_bytree": 0.8194,
    "gamma": 1.0105,
    "lambda": 2.3737,
    "alpha": 0.0021,
    "scale_pos_weight": 35,
}
NUM_ROUND, EARLY_STOP = 2000, 100         # cap on trees, patience on validation AUC-PR (as Phase 1)
MIN_FIRST, MIN_LIFT, N_BOOT = 0.70, 0.005, 1000
SCORE_SCALE = {"pdo": 3, "anchor_score": 50, "anchor_odds": 1 / 1000}   # 50 = odds 1:1000, +3 doubles


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


# ------------------------------------------------------------------------------- T1 data
def load_data(csv_path=None):
    """The OpenML dataset (or a local CSV with the same columns), split exactly as Phase 1."""
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        log("Downloading OpenML dataset 1597 (1 to 3 minutes the first time, then cached)...")
        df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(str).astype(int)          # labels arrive as text categories
    feats = [c for c in df.columns if c != "Class"]            # V1..V28 and Amount
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df["Class"], random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["Class"], random_state=42)
    for name, part in [("train", tr), ("validation", va), ("test", te)]:
        log(f"{name:<11} rows={len(part):>7,}  frauds={part['Class'].sum():>4}")
    return tr, va, te, feats


# ------------------------------------------------------------------------------- helpers
def logit(s):
    s = np.clip(np.asarray(s, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(s / (1 - s))


def ratio_threshold(y, s, r):
    """Lowest score cutoff where false positives per fraud caught stay at or below r (as Phase 1)."""
    order = np.argsort(-s)
    tp, fp = np.cumsum(y[order]), np.cumsum(1 - y[order])
    return s[order][np.where(fp <= r * tp)[0].max()]


def train_seed(seed, d):
    """One XGBoost model with early stopping on validation AUC-PR; keeps only the best trees."""
    params = {**PARAMS, "seed": seed, "nthread": os.cpu_count()}
    b = xgb.train(params, d["dtr"], num_boost_round=NUM_ROUND, evals=[(d["dva"], "validation")],
                  early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    return b[: b.best_iteration + 1]


def paired_bootstrap(y, s_new, s_old, n=N_BOOT, seed=42):
    """95% interval of (new - old) test AUC-PR, resampling the same test rows for both models."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum():
            diffs.append(average_precision_score(y[i], s_new[i]) - average_precision_score(y[i], s_old[i]))
    return np.percentile(diffs, [2.5, 97.5])


def pr_chart(y, s, path):
    p, r, _ = precision_recall_curve(y, s)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r, p, color="#2a78d6", lw=2)
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision",
           title=f"Test precision-recall, AUC-PR {average_precision_score(y, s):.3f}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------- T5 gate
def gate(client, y_te, s_new, X_te, feats, test_ap):
    """Compare the candidate with the registry's current champion. Returns (passed, details)."""
    try:
        champ = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except Exception:
        champ = None
    if champ is None:
        ok = test_ap >= MIN_FIRST
        return ok, {"rule": f"first model: test AUC-PR >= {MIN_FIRST}", "champion_version": "none"}
    old = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    s_old = old.predict(xgb.DMatrix(X_te, feature_names=feats))
    old_ap = average_precision_score(y_te, s_old)
    lo, hi = paired_bootstrap(y_te, s_new, s_old)
    lift = test_ap - old_ap
    ok = bool(lift >= MIN_LIFT and lo > 0)
    return ok, {"rule": f"lift >= {MIN_LIFT} and 95% interval above 0", "champion_version": champ.version,
                "champion_test_auc_pr": round(old_ap, 4), "lift": round(lift, 4),
                "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


# ------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--data-csv", default=os.environ.get("FRAUD_DATA_CSV"),
                    help="optional local CSV with columns V1..V28, Amount, Class (default: download from OpenML)")
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    log(f"MLflow tracking server: {a.tracking_uri}, experiment '{EXPERIMENT}'")

    # T1
    tr, va, te, feats = load_data(a.data_csv)
    X_tr, y_tr = tr[feats].values, tr["Class"].values
    X_va, y_va = va[feats].values, va["Class"].values
    X_te, y_te = te[feats].values, te["Class"].values
    d = {"dtr": xgb.DMatrix(X_tr, label=y_tr, feature_names=feats),
         "dva": xgb.DMatrix(X_va, label=y_va, feature_names=feats)}

    with mlflow.start_run(run_name="champion-retrain") as parent:
        mlflow.log_params({**{k: v for k, v in PARAMS.items()}, "num_round": NUM_ROUND,
                           "early_stopping_rounds": EARLY_STOP, "seeds": str(a.seeds),
                           "train_rows": len(tr), "train_frauds": int(y_tr.sum()), "xgboost": xgb.__version__})

        # T2: one nested run per seed
        models, rows = {}, []
        for seed in a.seeds:
            with mlflow.start_run(run_name=f"seed-{seed}", nested=True):
                t0 = time.time()
                b = train_seed(seed, d)
                s_va = b.predict(xgb.DMatrix(X_va, feature_names=feats))
                s_te = b.predict(xgb.DMatrix(X_te, feature_names=feats))
                m = {"val_auc_pr": average_precision_score(y_va, s_va),
                     "test_auc_pr": average_precision_score(y_te, s_te),
                     "trees": b.num_boosted_rounds(), "train_seconds": time.time() - t0}
                mlflow.log_param("seed", seed)
                mlflow.log_metrics(m)
                models[seed] = (b, s_va, s_te)
                rows.append({"seed": seed, **m})
                log(f"seed {seed}: trees={m['trees']:>4}  val AUC-PR={m['val_auc_pr']:.4f}  "
                    f"test AUC-PR={m['test_auc_pr']:.4f}  ({m['train_seconds']:.0f} s)")

        # T3: representative seed, calibration, cutoff, test metrics
        seeds_tbl = pd.DataFrame(rows)
        mean_ap = seeds_tbl["test_auc_pr"].mean()
        rep = int(seeds_tbl.loc[(seeds_tbl["test_auc_pr"] - mean_ap).abs().idxmin(), "seed"])
        b, s_va, s_te = models[rep]
        platt = LogisticRegression(penalty=None, max_iter=1000).fit(logit(s_va).reshape(-1, 1), y_va)
        p_te = platt.predict_proba(logit(s_te).reshape(-1, 1))[:, 1]
        thr = float(ratio_threshold(y_va, s_va, 5))
        flag = s_te >= thr
        test_ap = average_precision_score(y_te, s_te)
        metrics = {"test_auc_pr": test_ap, "test_auc_pr_3seed_mean": mean_ap,
                   "test_auc_pr_3seed_range": seeds_tbl["test_auc_pr"].max() - seeds_tbl["test_auc_pr"].min(),
                   "val_auc_pr": average_precision_score(y_va, s_va),
                   "test_log_loss_raw": log_loss(y_te, np.clip(s_te, 1e-7, 1 - 1e-7)),
                   "test_log_loss_platt": log_loss(y_te, p_te),
                   "test_detection_rate_5to1": flag[y_te == 1].mean(),
                   "test_fp_per_fraud_5to1": flag[y_te == 0].sum() / max(flag[y_te == 1].sum(), 1),
                   "representative_seed": rep, "trees": b.num_boosted_rounds()}
        mlflow.log_metrics(metrics)
        log(f"representative seed {rep}: test AUC-PR {test_ap:.4f} (3-seed mean {mean_ap:.4f}), "
            f"cutoff {thr:.8f}, detection {metrics['test_detection_rate_5to1']:.1%} at "
            f"{metrics['test_fp_per_fraud_5to1']:.2f} FP per fraud")

        # T4: log the model and what serving needs
        scoring = {"platt_a": float(platt.intercept_[0]), "platt_b": float(platt.coef_[0][0]),
                   "thr_5to1": thr, "features": feats, **SCORE_SCALE, "explain_alerts_only": False}
        sample = pd.concat([te[te["Class"] == 1], te[te["Class"] == 0].sample(n=126, random_state=7)])
        X_s = sample[feats].values
        parity = {"features": feats, "rows": X_s.tolist(),
                  "raw_score": b.predict(xgb.DMatrix(X_s, feature_names=feats)).tolist(),
                  "fraud_probability": platt.predict_proba(
                      logit(b.predict(xgb.DMatrix(X_s, feature_names=feats))).reshape(-1, 1))[:, 1].tolist()}
        mlflow.log_dict(scoring, "serving/scoring.json")
        mlflow.log_dict(parity, "serving/parity_sample.json")
        mlflow.log_table(seeds_tbl, "seeds.json")
        with tempfile.TemporaryDirectory() as tmp:
            pr_chart(y_te, s_te, os.path.join(tmp, "test_pr_curve.png"))
            mlflow.log_artifact(os.path.join(tmp, "test_pr_curve.png"), "charts")
        info = mlflow.xgboost.log_model(
            b, name="model", model_format="json",
            signature=infer_signature(pd.DataFrame(X_te[:5], columns=feats), s_te[:5]),
            input_example=pd.DataFrame(X_te[:2], columns=feats))

        # T5: gate, register, alias
        passed, details = gate(client, y_te, s_te, X_te, feats, test_ap)
        mlflow.log_dict(details, "gate.json")
        mlflow.set_tag("gate", "passed" if passed else "rejected")
        mv = mlflow.register_model(info.model_uri, MODEL_NAME)
        tags = {"gate": "passed" if passed else "rejected", "test_auc_pr": f"{test_ap:.4f}",
                "thr_5to1": repr(thr), "representative_seed": str(rep), "run_id": parent.info.run_id,
                **{k: str(v) for k, v in details.items()}}
        for k, v in tags.items():
            client.set_model_version_tag(MODEL_NAME, mv.version, k, v)
        log(f"registered {MODEL_NAME} version {mv.version}; gate: {details}")
        if passed:
            client.set_registered_model_alias(MODEL_NAME, ALIAS, mv.version)
            log(f"PASSED: version {mv.version} is now '{ALIAS}'")
        else:
            log(f"REJECTED: version {mv.version} registered without the '{ALIAS}' alias")


if __name__ == "__main__":
    main()
