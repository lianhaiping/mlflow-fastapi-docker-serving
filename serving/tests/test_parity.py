"""
test_parity.py - does the service give exactly the scores training computed? (Phase 1's live check, locally.)

Uses the REAL exported model and the 200 test transactions train_mlflow.py logged with their offline
scores (74 frauds + 126 goods). Skipped when serving/model/parity_sample.json is absent, e.g. in CI,
which has neither the data nor the MLflow server.

    pytest serving/tests -v                          # in-process, no server needed
    PARITY_URL=http://127.0.0.1:8080 pytest serving/tests/test_parity.py -v
                                                     # the same check against a running container
"""
import json
import os

import numpy as np
import pytest

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
SAMPLE = os.path.join(MODEL_DIR, "parity_sample.json")
pytestmark = pytest.mark.skipif(not os.path.exists(SAMPLE), reason="no exported model (run export_model.py)")


@pytest.fixture(scope="module")
def sample():
    with open(SAMPLE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def predictions(sample):
    tx = [dict(zip(sample["features"], row)) for row in sample["rows"]]
    url = os.environ.get("PARITY_URL")
    if url:                                       # a running service: the real HTTP path
        import httpx
        r = httpx.post(f"{url}/score", json={"transactions": tx}, timeout=30)
    else:                                         # in-process, on the exported model
        from fastapi.testclient import TestClient

        from serving.app.main import app
        os.environ["MODEL_DIR"] = MODEL_DIR
        with TestClient(app) as c:
            r = c.post("/score", json={"transactions": tx})
    assert r.status_code == 200
    return r.json()["predictions"]


def test_raw_scores_match(sample, predictions):
    served = np.array([p["raw_score"] for p in predictions])
    assert np.allclose(served, sample["raw_score"], rtol=0, atol=1e-6)


def test_calibrated_probabilities_match(sample, predictions):
    served = np.array([p["fraud_probability"] for p in predictions])
    assert np.allclose(served, sample["fraud_probability"], rtol=0, atol=1e-6)


def test_every_alert_has_reasons(predictions):
    assert all(p["reasons"] for p in predictions if p["alert_5to1"])
