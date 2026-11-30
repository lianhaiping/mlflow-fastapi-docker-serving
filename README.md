# Serving an ML Model with MLflow, FastAPI and Docker: Tracked, Gated, Tested and Containerized

[![serving-ci](https://github.com/lianhaiping/mlflow-fastapi-docker-serving/actions/workflows/serving-ci.yml/badge.svg)](https://github.com/lianhaiping/mlflow-fastapi-docker-serving/actions/workflows/serving-ci.yml)

A real-time scoring service for an XGBoost fraud model, built the vendor-neutral way: every training run tracked in **MLflow**, every candidate registered and promoted only by an automated **release gate**, the approved model served by a **FastAPI** service in a **Docker** image I build myself, with **parity tests** proving the served scores equal training's, and **CI** that tests and builds the image on every push.

This is Phase 2 of a three-part project. [Phase 1](https://github.com/lianhaiping/sagemaker-fraud-xgboost-pipeline) trained, gated and deployed the same model on Amazon SageMaker using AWS's prebuilt containers. Phase 2 takes the same champion off AWS's containers and owns the whole path from training run to running container.

![ML model release flow on AWS](docs/release-flow.png)

*The production release flow this project builds toward. Phase 2 covers MLflow tracking, registry and gate, the FastAPI service with API and parity tests, the Docker image and CI; Phase 3 adds delivery and monitoring on AWS. Details in [Production release flow, and where this repo fits](#production-release-flow-and-where-this-repo-fits).*

**Results**

| Measure | Value |
| --- | --- |
| Test AUC-PR, representative seed | **0.8455** (3-seed mean 0.8450, range 0.004; Phase 1: 0.847) |
| Calibration (test log loss, raw to Platt) | 0.0030 to **0.0027** |
| Detection at the 5:1 alert cutoff | **85.1%** of frauds at **5.27** false positives per fraud |
| Release gate on a one-seed retrain | **Rejected**: lift -0.0029, 95% paired-bootstrap interval [-0.0086, +0.0015] |
| Docker image | **507 MB** on disk, **119 MB** compressed |
| Parity, served vs training | **Exact** for 200 test transactions (all 74 test frauds), to 0.000001, in-process, over HTTP and inside the container |
| Latency inside the container, one transaction with reason codes | **p50 4.6 ms, p99 7.4 ms** (model alone 1 to 2 ms) |

## What Phase 2 adds

| | Phase 1 (SageMaker) | Phase 2 (this repo) |
| --- | --- | --- |
| Experiment tracking | CSV files written by the pipeline | MLflow runs: parameters, metrics, charts, model, compared in the UI |
| Model registry | SageMaker Model Registry | MLflow Model Registry; the `champion` alias marks the approved version |
| Release gate | In the training pipeline | Same rule, enforced through the registry: every candidate registered, only a pass moves the alias |
| Serving code | `inference.py` inside AWS's XGBoost image | A FastAPI service with a validated request contract |
| Container | Built and patched by AWS | Built by me from a Dockerfile: slim base, non-root user, health check |
| Automation | Scripts run by hand | Tests and an image build on every push (GitHub Actions) |

## How it works

```
train_mlflow.py ── retrain the champion (3 seeds), Platt calibration, 5:1 cutoff
      │                     │ logs runs, metrics, charts, scoring.json, the model
      │                     ▼
      │              MLflow tracking server ── Model Registry: fraud-xgb v1, v2, ...
      │                     ▲
      └── release gate ─────┘  register every candidate; move @champion only if it passes
                               (first model: test AUC-PR >= 0.70; later: lift >= 0.005 and interval above 0)

export_model.py ── reads fraud-xgb@champion ──► serving/model/ (xgboost-model.json + scoring.json)

docker build ──► image fraud-scoring:model-v1 (model baked in: no runtime dependency on MLflow)
docker run   ──► uvicorn ─► FastAPI (serving/app/main.py) ─► Scorer (serving/app/scoring.py)
                 /health, /score: raw score, calibrated probability, 0-100 score, 5:1 alert, top 3 TreeSHAP reasons
```

The model is baked into the image at build time, so each image is immutable and self-contained: the tag names the model version inside, and rolling back means running the previous image.

## Repository layout

```
mlflow-fastapi-docker-serving/
├── README.md
├── LICENSE
├── pytest.ini
├── .gitignore
├── .github/workflows/serving-ci.yml   CI: tests, then build the image and smoke-test a container
├── docs/release-flow.png              the production release flow diagram
└── serving/
    ├── train_mlflow.py                retrain, track in MLflow, gate, register, set the alias
    ├── export_model.py                copy the champion from the registry into serving/model/
    ├── app/
    │   ├── main.py                    the FastAPI app: request contract, start-up check, timing, /health, /score
    │   └── scoring.py                 the model maths: score, TreeSHAP reasons, Platt, 0-100 score, alert
    ├── tests/                         API tests (stand-in model) and parity tests (real model)
    ├── latency.py                     p50/p95/p99 of a running service
    ├── Dockerfile                     the image recipe
    ├── .dockerignore                  keeps tests, training code and the parity sample out of the image
    ├── requirements.txt               laptop environment: training, MLflow, API, tests
    └── requirements-serve.txt         image environment: only what serving needs (xgboost-cpu, no MLflow)
```

## Running it

Requirements: Python 3.11 to 3.13 and Docker. The commands below are PowerShell on Windows; on macOS or Linux use `source .venv/bin/activate` and forward slashes.

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r serving\requirements.txt

# 2. MLflow server, in its own terminal (everything is kept in mlflow_store/, git-ignored)
mkdir mlflow_store; cd mlflow_store
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000 --workers 1

# 3. Train, gate and register (downloads the data the first time; 5 to 10 minutes)
python serving/train_mlflow.py              # version 1 becomes @champion
python serving/train_mlflow.py --seeds 1    # a challenger: registered, rejected by the gate
python serving/export_model.py              # champion -> serving/model/
pytest                                      # 10 passed

# 4. Serve it directly, then in a container
uvicorn serving.app.main:app --port 8080    # http://127.0.0.1:8080/docs
docker build -t fraud-scoring:model-v1 serving
docker run -d --name fraud-svc -p 8080:8080 fraud-scoring:model-v1

# 5. Check the container: parity over HTTP, then latency
$env:PARITY_URL = "http://127.0.0.1:8080"; pytest serving/tests/test_parity.py -v; Remove-Item Env:PARITY_URL
python serving/latency.py
docker rm -f fraud-svc
```

On Windows, keep `--workers 1` on the MLflow server: with several workers one can crash at start-up and later requests to it hang.

## The API

`POST /score` takes 1 to 1,000 transactions with 29 named fields (`V1` to `V28`, `Amount`). A missing field, a non-number or a batch outside that range is rejected with HTTP 422 naming the field, before any model code runs.

```json
{"transactions": [{"V1": -1.36, "V2": -0.07, "...": 0.0, "V28": -0.02, "Amount": 149.62}]}
```

A test fraud from the parity sample, as the container answers it:

```json
{
  "model_name": "fraud-xgb",
  "model_version": "1",
  "predictions": [{
    "raw_score": 0.9946,
    "fraud_probability": 0.9615,
    "score_0_100": 93.8,
    "alert_5to1": true,
    "reasons": [
      {"feature": "V14", "contribution": 4.7929},
      {"feature": "V10", "contribution": 1.7909},
      {"feature": "V17", "contribution": 0.992}
    ]
  }]
}
```

`GET /health` returns the model name and version, and every response carries an `X-Process-Time-Ms` header with the time spent inside the service.

## Tests

| Test | Model | Runs | Checks |
| --- | --- | --- | --- |
| `test_api.py` (7) | A stand-in XGBoost model trained on random data | Laptop and CI, in-process | Health, response fields and ranges, an obvious fraud alerting with V14 as top reason, batch order, four kinds of bad request rejected with 422 |
| `test_parity.py` (3) | The exported champion | Laptop: in-process, against uvicorn, and against the container (set `PARITY_URL`) | Raw scores and calibrated probabilities equal training's to 0.000001 for 200 test transactions; every alert has reasons |
| CI image job | A stand-in model | GitHub Actions | The image builds from scratch, starts as a non-root user, and answers `/health` and `/score` |

CI skips the parity tests because the real model and data never enter the repository; they run wherever the exported model exists.

## Design decisions

| Decision | Why |
| --- | --- |
| Model baked into the image | Immutable, self-contained images; the tag names the model; rollback runs the previous image; no runtime dependency on MLflow |
| Registry alias `champion`, not version numbers | Serving asks for the approved model by name; promotion and rollback move one pointer |
| Every candidate registered, only the gate moves the alias | A full audit trail, with the gate's lift and interval stored as version tags |
| Gate needs material lift and an interval above zero | "Beats the champion" alone would promote noise: the 3-seed range is 0.004 |
| Parity tests at three levels | Catch training/serving skew: wrong export, library version, column order, rounded cutoff, packaging |
| Feature list checked at start-up | A model expecting different columns refuses to start instead of scoring garbage |
| Named JSON fields, validated by Pydantic | A swapped or missing column is rejected with its name, not silently mis-scored |
| `xgboost-cpu`, slim base, non-root user, `.dockerignore` | A smaller image, a smaller attack surface, no test data in production |
| Layer order: packages before code before model | A code change or a new model rebuilds only the last, cheap layers |

**A latency note.** Measured through Docker Desktop's port forwarding on Windows, the service looked like 52 ms. Measuring one layer at a time showed the model takes 1 to 2 ms and the service 4.6 ms when called from inside the container; the gap was the port forwarding, and the timing middleware was counting the wait for the request body. Measure where production traffic comes from.

## Production release flow, and where this repo fits

The diagram at the top shows the full flow. Every release candidate, whether a first model, a retrain or a code change, follows one path. Two decisions are human; everything else is automated by GitHub Actions (or Jenkins), with MLflow for tracking, registry and versioning and AWS for running the service. Registering a model makes it a *candidate*, not an approved release: releases go through git, and production needs its own sign-off.

| # | Stage | What happens | Who |
| --- | --- | --- | --- |
| 1 | Change | A model is trained or retrained, or code is pushed, in a secure cloud workspace or CI, not on laptops | Developer |
| 2 | Train and track | Parameters, metrics, data version and the model are logged as an MLflow run | Automatic |
| 3 | Register and gate | Every model becomes a registry version; the gate checks performance (lift, bootstrap interval above 0), plus data, fairness and explainability checks where the model's risk requires; a pass moves `@champion`, which marks a candidate | Automatic |
| 4 | Release pull request | Pins the exact `model_version: N` and its checksum in `model.yaml`, or carries the code change; a reviewer merges. **Decision 1, release selection** | Model development team |
| 5 | CI checks | Confirm version N has `gate = passed`, export it, run API tests and in-process parity (saved model = training) | Automatic |
| 6 | Build image, tag once | Immutable tag: model version + commit | Automatic |
| 7 | Test the image | The CI runner starts the container on a temporary `localhost/score` endpoint; container parity (container = saved model) and a vulnerability scan; a failing image never reaches the registry | Automatic |
| 8 | Push to ECR, sign digest | Only a passing image is pushed; the `sha256` digest is signed and gets an SBOM | Automatic |
| 9 | Deploy to staging | CD deploys by digest behind a load balancer in a separate AWS account; health, schema and inference smoke tests | Automatic |
| 10 | Release approval | Staging results reviewed. **Decision 2, production authorization** | Model risk, business owner |
| 11 | Deploy to production | Same digest, live endpoint at 0% traffic via weighted routing (ECS: ALB weighted / blue-green; EKS: Argo Rollouts + ingress or mesh) | Automatic |
| 12 | Smoke test, canary | Smoke tests, then 10% of traffic; configured alarms roll back automatically | Automatic |
| 13 | Full traffic, monitoring | The monitoring and retraining loop takes over: drift, delayed-label performance, business outcomes, latency | Automatic |

**Tests.** API tests follow the code; parity tests follow the model against one answer key (the training-time scores), in-process and then inside the image, so a failure shows where to look; smoke tests follow each deployment.

**The CI runner** in production is ephemeral and self-hosted in the AWS account (for example AWS CodeBuild as a GitHub Actions runner, or Actions Runner Controller on EKS), so the real model and golden set never leave AWS. This repo's CI uses GitHub-hosted runners and a stand-in model.

**Where this repo fits.** Phase 2 builds stages 2 to 3 (MLflow tracking, registry and gate), stage 5 (export, API tests, in-process parity), and stages 6 to 7 locally (image build, container parity), plus CI that tests and builds the image on every push. Phase 3 adds the rest on AWS: the release pull request, CI with the real model through an OIDC role and a hosted MLflow (a SageMaker AI MLflow App), scan, push to ECR and signing, CD to staging and production with approval, smoke tests and a canary, and a monitoring loop (a scheduled Evidently job tracking drift in MLflow, with alerts triggering a retrain through the same gate).

## Data

Credit card fraud dataset ([OpenML 1597](https://www.openml.org/d/1597)): 284,807 transactions by European cardholders over two days in September 2013, 492 frauds (0.17%), 28 anonymized PCA features plus the amount. `train_mlflow.py` downloads it and makes the same 70/15/15 split as Phase 1 (344 / 74 / 74 frauds). No data, models or MLflow files are stored in this repository.

## License

MIT. See [LICENSE](LICENSE).
