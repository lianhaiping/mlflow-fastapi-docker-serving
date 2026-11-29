"""
latency.py - how fast does the running service answer one transaction at a time?

Sends N single-transaction requests one after another (like card authorizations arriving one by one)
and reports two times per request:
    round trip    measured here: network + service, what a caller actually waits
    in service    the service's own X-Process-Time-Ms header: validation + scoring + reason codes

    python serving/latency.py                                  # the local container, port 8080
    python serving/latency.py --url http://<public-ip>:8080    # ECS Fargate (Task 5)
"""
import argparse
import json
import os
import time

import httpx
import numpy as np

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "parity_sample.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("-n", type=int, default=500)
    a = ap.parse_args()

    if os.path.exists(SAMPLE):                     # real test transactions when available
        with open(SAMPLE) as f:
            rows = json.load(f)["rows"]
    else:
        rows = [[0.0] * len(FEATURES)]
    with httpx.Client(base_url=a.url, timeout=10) as c:
        print("health:", c.get("/health").json())
        for row in rows[:20]:                      # warm-up: first calls are slower
            c.post("/score", json={"transactions": [dict(zip(FEATURES, row))]})
        rt, svc = [], []
        for i in range(a.n):
            body = {"transactions": [dict(zip(FEATURES, rows[i % len(rows)]))]}
            t0 = time.perf_counter()
            r = c.post("/score", json=body)
            rt.append((time.perf_counter() - t0) * 1000)
            svc.append(float(r.headers["X-Process-Time-Ms"]))
    for name, v in [("round trip", rt), ("in service", svc)]:
        p50, p95, p99 = np.percentile(v, [50, 95, 99])
        print(f"{name:<11} p50 {p50:6.2f} ms   p95 {p95:6.2f} ms   p99 {p99:6.2f} ms   (n={len(v)})")


if __name__ == "__main__":
    main()
