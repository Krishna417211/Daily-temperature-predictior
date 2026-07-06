# 📈 Daily Minimum Temperature Forecast API

Forecast future **daily minimum temperatures** with a [Prophet](https://facebook.github.io/prophet/)
time-series model, served over a clean **FastAPI**.

Originally the `Daily_Temperature.ipynb` notebook — refactored into a reproducible
project with a **pre-trained model that ships ready to run**.

---

## ✨ Highlights

- 🚀 **FastAPI** with interactive Swagger docs at `/docs`.
- 📦 **Pre-trained Prophet model committed** — clone, install, forecast. No training needed.
- 🔁 **Reproducible** — dataset auto-downloads, one command retrains.
- 📅 **Real forecasting** — predict any horizon (1–3650 days) with uncertainty bands.
- ✅ **Validated** query params (bad input → `422`).

---

## 🗂️ Project structure

```
Daily-temperature-predictior/
├─ Daily_Temperature.ipynb          # original notebook (unchanged)
├─ src/daily_temp/
│   ├─ data.py         # download + load the Melbourne daily-min-temps dataset
│   ├─ train.py        # notebook logic as .py: holdout RMSE + full-fit serving model
│   └─ model.py        # load serialized Prophet model + forecast helper
├─ app/
│   ├─ main.py         # FastAPI: /forecast, /health, /model/info
│   └─ schemas.py      # Pydantic response models
├─ models/
│   ├─ prophet_model.json    # pre-trained Prophet model (committed)
│   └─ prophet_meta.json     # training range + holdout RMSE
├─ requirements.txt
└─ README.md
```

---

## 🚀 Quickstart

```bash
git clone https://github.com/Krishna417211/Daily-temperature-predictior.git
cd Daily-temperature-predictior
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** to try it in the browser.

> First install builds Prophet (via `cmdstanpy`); give it a minute.

---

## 📡 API reference

| Method | Path                    | Description                                 |
|--------|-------------------------|---------------------------------------------|
| `GET`  | `/health`               | Liveness + model-loaded flag                |
| `GET`  | `/model/info`           | Version, training range, holdout RMSE       |
| `GET`  | `/forecast?periods=N`   | Forecast the next `N` days (1–3650)         |

### Example — `curl`

```bash
curl "http://127.0.0.1:8000/forecast?periods=5"
```

```json
{
  "model_version": "1.0.0",
  "train_end": "1990-12-31",
  "horizon_days": 5,
  "forecast": [
    {"date": "1991-01-01", "yhat": 14.86, "yhat_lower": 11.60, "yhat_upper": 18.19},
    {"date": "1991-01-02", "yhat": 14.94, "yhat_lower": 11.53, "yhat_upper": 18.19}
  ]
}
```

### Example — Python

```python
import requests
r = requests.get("http://127.0.0.1:8000/forecast", params={"periods": 30})
for point in r.json()["forecast"]:
    print(point["date"], point["yhat"])
```

---

## 🧠 The model

A **Prophet** model with yearly seasonality (weekly/daily off), matching the notebook.

- **Dataset:** the classic [Melbourne daily minimum temperatures](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv)
  (1981–1990, 3650 days). Downloads automatically on first run.
- **Evaluation:** trained on 1981–1989, tested on 1990 → **holdout RMSE ≈ 2.51 °C**.
- **Serving model:** refit on all 10 years, so forecasts extend from 1990-12-31 onward.

Forecasts include `yhat` plus an uncertainty interval (`yhat_lower`/`yhat_upper`).
Because the data ends in 1990, forecast dates start in 1991 — the model captures the
seasonal cycle rather than predicting a specific calendar year.

---

## 🔁 Reproduce / retrain

```bash
PYTHONPATH=src python -m daily_temp.train
```

Writes fresh `models/prophet_model.json` + `prophet_meta.json`; the API loads them on startup.

---

## 🛠️ Tech stack

FastAPI · Uvicorn · Prophet · pandas · NumPy · scikit-learn · Pydantic
