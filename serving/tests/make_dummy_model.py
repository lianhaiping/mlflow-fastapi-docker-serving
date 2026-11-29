"""
make_dummy_model.py - a tiny stand-in model, so tests and CI can run without the real data or MLflow.

It trains a few XGBoost trees on random numbers with the real feature names, and writes the same
two files export_model.py writes (xgboost-model.json, scoring.json). The API tests use it to check
the plumbing (requests, validation, answers); test_parity.py checks the real model separately.

    python serving/tests/make_dummy_model.py serving/model      # what the CI workflow runs
"""
import json
import os
import sys

import numpy as np
import xgboost as xgb

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make(out_dir):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, len(FEATURES)))
    y = (X[:, 13] < -1.5).astype(int)                       # "fraud" when V14 is very low
    b = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": 0.3, "seed": 1},
                  xgb.DMatrix(X, label=y, feature_names=FEATURES), num_boost_round=20)
    os.makedirs(out_dir, exist_ok=True)
    b.save_model(os.path.join(out_dir, "xgboost-model.json"))
    scoring = {"platt_a": 0.0, "platt_b": 1.0, "thr_5to1": 0.5, "features": FEATURES, "pdo": 3,
               "anchor_score": 50, "anchor_odds": 0.001, "explain_alerts_only": False,
               "model_name": "dummy", "model_version": "0"}
    with open(os.path.join(out_dir, "scoring.json"), "w") as f:
        json.dump(scoring, f, indent=2)
    return out_dir


if __name__ == "__main__":
    print("dummy model written to", make(sys.argv[1] if len(sys.argv) > 1 else "model"))
