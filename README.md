# AI Project Effort Estimator

A machine learning dashboard that estimates software development effort, cost, and duration from project characteristics.

## Live dashboard

https://cynbit-effort-estimator.streamlit.app

## Dataset and model

The project uses the Desharnais software estimation dataset, which contains 81 projects. A linear regression pipeline predicts effort in hours.

### Evaluation

| Metric | Test result |
|---|---:|
| MAE | 2,289.43 |
| MSE | 10,598,926.97 |
| R² | 0.1693 |

The model has limited predictive accuracy. Cost and duration are approximate and depend on the hourly rate, team size, and monthly working hours entered in the dashboard.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 train.py
streamlit run app.py
```

## Tests and Docker

```bash
python3 -m pytest -v
docker build -t ai-effort-estimator .
docker run --rm -p 8501:8501 ai-effort-estimator
```

GitHub Actions runs the tests and builds the Docker image on pushes and pull requests to `main`.

