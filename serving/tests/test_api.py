"""
test_api.py - does the service behave like an API should? Runs on the dummy model, so it works anywhere
(your laptop and GitHub Actions). Run from the repo root:  pytest serving/tests -v
"""


def test_health(dummy_client):
    r = dummy_client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_name": "dummy", "model_version": "0"}


def test_score_one(dummy_client, transaction):
    r = dummy_client.post("/score", json={"transactions": [transaction]})
    assert r.status_code == 200
    p = r.json()["predictions"]
    assert len(p) == 1
    assert set(p[0]) == {"raw_score", "fraud_probability", "score_0_100", "alert_5to1", "reasons"}
    assert 0 <= p[0]["raw_score"] <= 1 and 0 <= p[0]["fraud_probability"] <= 1
    assert 0 <= p[0]["score_0_100"] <= 100
    assert "X-Process-Time-Ms" in r.headers


def test_suspicious_transaction_alerts_with_reason(dummy_client, transaction):
    # The dummy model calls a very low V14 "fraud": the alert fires and V14 is the top reason
    r = dummy_client.post("/score", json={"transactions": [{**transaction, "V14": -4.0}]})
    p = r.json()["predictions"][0]
    assert p["alert_5to1"] is True
    assert p["reasons"][0]["feature"] == "V14"
    assert all(x["contribution"] > 0 for x in p["reasons"])      # reasons only push towards fraud


def test_batch_keeps_order(dummy_client, transaction):
    batch = [transaction, {**transaction, "V14": -4.0}, transaction]
    p = dummy_client.post("/score", json={"transactions": batch}).json()["predictions"]
    assert [x["alert_5to1"] for x in p] == [False, True, False]


def test_missing_field_is_rejected(dummy_client, transaction):
    bad = {k: v for k, v in transaction.items() if k != "Amount"}
    r = dummy_client.post("/score", json={"transactions": [bad]})
    assert r.status_code == 422                                  # FastAPI names the missing field


def test_text_instead_of_number_is_rejected(dummy_client, transaction):
    r = dummy_client.post("/score", json={"transactions": [{**transaction, "Amount": "ten"}]})
    assert r.status_code == 422


def test_empty_and_oversized_batches_are_rejected(dummy_client, transaction):
    assert dummy_client.post("/score", json={"transactions": []}).status_code == 422
    assert dummy_client.post("/score", json={"transactions": [transaction] * 1001}).status_code == 422
