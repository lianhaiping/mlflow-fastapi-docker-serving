"""
scoring.py - turns transactions into scores and reason codes. Phase 1's inference.py, without AWS.

WHAT CHANGED FROM PHASE 1
    Phase 1's inference.py had to follow AWS's serving contract (model_fn, input_fn, predict_fn,
    output_fn), because AWS's XGBoost container called it. Here nothing calls us but our own FastAPI
    app, so the same logic becomes one small class with a plain method: Scorer.score(X).
    The maths is unchanged, and tests/test_parity.py checks that the scores match the offline ones.

WHAT IT LOADS (the model folder, written by export_model.py and copied into the Docker image)
    model/
    ├── xgboost-model.json   the trained trees
    └── scoring.json         Platt calibration (a, b), score scale, feature names, 5:1 cutoff,
                             model name and version, and whether to explain every row or only alerts

WHAT IT RETURNS, for each transaction
    raw_score          the model's output (a probability on the weighted training scale, not a true rate)
    fraud_probability  Platt calibration: sigmoid(a + b * logit(raw_score)), fitted on validation
    score_0_100        50 + 3 * log2(odds / 0.001), capped: 50 = odds 1:1000, +3 points doubles the odds
    alert_5to1         raw_score at or above the cutoff chosen on validation for 5 false positives per fraud
    reasons            the top 3 features by positive TreeSHAP contribution (what pushed it towards fraud)
"""
import json
import os

import numpy as np
import xgboost as xgb

TOP_K = 3                  # reasons returned per transaction


class Scorer:
    """Loads the model once, then scores any number of transactions."""

    def __init__(self, model_dir):
        self.booster = xgb.Booster()
        self.booster.load_model(os.path.join(model_dir, "xgboost-model.json"))
        with open(os.path.join(model_dir, "scoring.json")) as f:
            self.settings = json.load(f)
        self.features = self.settings["features"]          # V1..V28, Amount: the column order the trees expect

    def score(self, X):
        """X: a NumPy array, one row per transaction, columns in self.features order."""
        sc = self.settings
        X = np.asarray(X, dtype=float)
        raw = self.booster.predict(xgb.DMatrix(X, feature_names=self.features))

        # TreeSHAP: XGBoost splits each row's log-odds into one contribution per feature + a bias.
        # Explaining every row costs more than scoring it, so scoring.json can limit it to alerts.
        contribs = np.zeros((len(raw), X.shape[1]))
        rows = np.where(raw >= sc["thr_5to1"])[0] if sc.get("explain_alerts_only") else np.arange(len(raw))
        if len(rows):
            dm = xgb.DMatrix(X[rows], feature_names=self.features)
            contribs[rows] = self.booster.predict(dm, pred_contribs=True)[:, :-1]   # last column = bias

        # Calibration and the 0-100 score, both from the log-odds
        r = np.clip(raw.astype(float), 1e-9, 1 - 1e-9)
        log_odds = sc["platt_a"] + sc["platt_b"] * np.log(r / (1 - r))
        prob = 1 / (1 + np.exp(-log_odds))
        points = sc["anchor_score"] + sc["pdo"] * (log_odds - np.log(sc["anchor_odds"])) / np.log(2)
        points = np.clip(points, 0, 100)

        out = []
        for i in range(len(raw)):
            top = np.argsort(-contribs[i])[:TOP_K]              # largest contributions first
            out.append({
                "raw_score": float(raw[i]),
                "fraud_probability": float(prob[i]),
                "score_0_100": round(float(points[i]), 1),
                "alert_5to1": bool(raw[i] >= sc["thr_5to1"]),
                "reasons": [{"feature": self.features[j], "contribution": round(float(contribs[i, j]), 4)}
                            for j in top if contribs[i, j] > 0],   # only features that push towards fraud
            })
        return out
