"""
export_model.py - copy the MLflow champion into serving/model/, ready to be baked into the Docker image.

WHY AN EXPORT STEP
    The service could ask MLflow for the champion every time it starts, but then every container
    would depend on the MLflow server being reachable (it is not, from AWS). Instead this script
    copies the champion's files into a plain folder at build time, and the Dockerfile copies that
    folder into the image. Each image is then self-contained: its tag says which model it serves,
    and rolling back means running the previous image.

WHAT IT WRITES
    serving/model/
    ├── xgboost-model.json     the trees of the version that holds the "champion" alias
    ├── scoring.json           calibration, cutoff, features, score scale + model name and version
    └── parity_sample.json     200 test transactions and their offline scores (for tests/test_parity.py;
                               kept out of the image by .dockerignore)

HOW TO RUN (from the repo root, with the MLflow server running)
    python serving/export_model.py
"""
import argparse
import json
import os

import mlflow
import mlflow.xgboost
from mlflow import MlflowClient

MODEL_NAME, ALIAS = "fraud-xgb", "champion"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)    # which version is the champion now
    print(f"{MODEL_NAME}@{ALIAS} = version {mv.version} (from run {mv.run_id})")

    os.makedirs(a.out, exist_ok=True)
    booster = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    booster.save_model(os.path.join(a.out, "xgboost-model.json"))

    # The scoring settings and parity sample were logged by train_mlflow.py on the same run
    scoring = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/serving/scoring.json")
    scoring.update({"model_name": MODEL_NAME, "model_version": str(mv.version)})
    with open(os.path.join(a.out, "scoring.json"), "w") as f:
        json.dump(scoring, f, indent=2)
    parity = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/serving/parity_sample.json")
    with open(os.path.join(a.out, "parity_sample.json"), "w") as f:
        json.dump(parity, f)

    for name in sorted(os.listdir(a.out)):
        print(f"  {name:<22} {os.path.getsize(os.path.join(a.out, name)):>10,} bytes")
    print(f"Exported to {a.out}")


if __name__ == "__main__":
    main()
