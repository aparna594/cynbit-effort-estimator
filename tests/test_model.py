import os
import joblib
import pandas as pd
import math

MODEL_PATH = "models/effort_model.pkl"


def test_model_exists():
    assert os.path.exists(MODEL_PATH)


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    model = joblib.load(MODEL_PATH)

    data = pd.DataFrame([{
        "TeamExp": 2,
        "ManagerExp": 3,
        "Transactions": 100,
        "Entities": 50,
        "PointsAjust": 200,
        "Language": 1
    }])

    prediction = float(model.predict(data)[0])

    assert math.isfinite(prediction)


def test_unknown_experience():
    model = joblib.load(MODEL_PATH)

    data = pd.DataFrame([{
        "TeamExp": float("nan"),
        "ManagerExp": float("nan"),
        "Transactions": 100,
        "Entities": 50,
        "PointsAjust": 200,
        "Language": 1
    }])

    prediction = float(model.predict(data)[0])

    assert math.isfinite(prediction)
