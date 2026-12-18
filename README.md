# ecomm-ml-platform: demand forecasting, deployed and monitored (Vertex AI / Azure ML / AWS ready)

End-to-end ML lifecycle for ecommerce demand: **validate -> train (LightGBM quantile) -> backtest -> serve (FastAPI/Docker) -> monitor (PSI + WAPE) -> retrain decision**, with the cloud packaging for **Google Vertex AI**, **Azure ML** and **AWS S3**.

> **Data is synthetic** (100 SKUs x 730 days, weekly/annual seasonality, promotions, price elasticity, Black Friday). Results show the pipeline works; they are not claims about a real business.

## Results (12-week hold-out, 8,400 SKU-days)
| Metric | Value |
|---|---|
| WAPE, LightGBM q50 | **22.1%** |
| WAPE, seasonal naive (same day last week) | 36.4% |
| WAPE, 28-day moving average | 29.9% |
| WAPE difference vs naive, paired bootstrap over SKUs | -14.9 to -13.6 pts (95% CI, excludes 0) |
| q90 coverage (target 90%) | 89.7% |
| API under load (1 uvicorn worker, sandbox, 16 threads, 20 rows/request) | 111.6 req/s, p50 136 ms, p95 234 ms, 0 errors |
| Drift monitor, stable week | PSI price 0.003, no retrain |
| Drift monitor, drifted week (price +25%, promo 8%->25%) | PSI price 0.394, promo 0.221, WAPE 22.2% -> 27.5%, **retrain triggered** |

## What is verified vs not
| Component | Status |
|---|---|
| Data validation gate, training, backtest, MLflow experiment tracking (file store), FastAPI, monitoring | **Run locally, 6 pytest tests pass** |
| Vertex AI pipeline (KFP v2: validate, train, metric gate, register) | **Compiled** to `pipeline.yaml`; test checks the components and the condition. **Not executed on a GCP project.** |
| Azure ML command job, managed online endpoint, deployment | **Parsed and schema-validated** with the `azure-ai-ml` SDK loaders. **Not deployed to a workspace.** |
| AWS S3 versioned model registry (push / promote / pull latest) | **Tested against moto**, not real AWS |
| Dockerfile (non-root user) | Written; **not built in this sandbox** (no Docker daemon) |

## Run
```bash
pip install -r requirements.txt pytest httpx moto boto3 kfp azure-ai-ml pyyaml mlflow-skinny
python src/gen_data.py artifacts/orders.parquet && python src/validate.py artifacts/orders.parquet
cd src && python train.py ../artifacts/orders.parquet ../artifacts/model_v1 && cd ..
python -m pytest -q tests
python scripts/drift_demo.py
MODEL_DIR=artifacts/model_v1 uvicorn app.main:app --port 8080 & python scripts/loadtest.py
# Cloud (needs your accounts):
python cloud/vertex/submit.py <gcp-project> <bucket>
az ml job create -f cloud/azureml/train_job.yml
```

## Data source and retrieval

- There is no live or real data source in this repository. All training and evaluation data is synthetic, generated locally by `src/gen_data.py` with a fixed seed (`seed=7`): 100 SKUs over 730 days from 2023-01-01, with weekly and annual seasonality, promotions, price elasticity and a Black Friday spike. Nothing is retrieved from an external system at run time.
- Because no real orders data is available to this project, there is no truthful live replacement to switch to; the synthetic label stays, and every metric in this README describes behaviour on generated data, not on a real business. To use real data, replace the generator output with an orders extract in the same schema (`date`, `sku`, `price`, `promo`, `units`) and re-run validation, training and the backtest before quoting any number.

## Error handling

- `src/validate.py` is the gate before training: it checks for missing values, duplicate SKU-date keys, negative units, non-positive prices and non-binary promotions, and the command-line entry point exits with status 1 when any check fails, so CI and the Vertex pipeline stop instead of training on bad data.
- The FastAPI service in `app/main.py` bounds every input field with Pydantic (for example `price > 0`, `dow` in 0-6, batch size 1-1000), so malformed rows are rejected before prediction. Prediction failures increment an error counter exposed on `/metrics` and return HTTP 500. One known weakness: the 500 response includes the raw exception text, which is fine for local debugging but should be replaced with a generic message before any shared deployment.
- Model files are loaded at import time, so a missing or wrong `MODEL_DIR` fails the service at startup rather than per request. MLflow tracking failure during training is caught and reported as skipped, so training still completes without a tracking server.

## Error analysis and limitations

- On the synthetic 12-week hold-out, LightGBM q50 WAPE is 22.1 percent against 36.4 percent for seasonal naive, and q90 coverage is 89.7 percent against a 90 percent target. These gaps partly reflect how learnable the generated seasonality and promotion effects are; expect worse and less stable numbers on real demand with stock-outs, returns and range changes, none of which are simulated.
- The drift monitor is demonstrated on an injected shift (price +25 percent, promotion rate 8 to 25 percent), where PSI and WAPE move enough to trigger retraining. That shows the plumbing works; it does not calibrate PSI thresholds for any real catalogue.
- Cloud paths are packaging checks, not deployments: the Vertex pipeline is compiled only, Azure ML specs are parsed only, the S3 registry is tested against moto, and the Dockerfile was not built in the original sandbox. Coverage is not measured; CI regenerates data, validates, trains and runs the pytest suite in `tests/`.
