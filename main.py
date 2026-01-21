from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

model = joblib.load("model.pkl")

app = FastAPI(title="Iris Prediction API")

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict")
def predict(data: IrisInput):
    try:
        values = [[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]]
        prediction = model.predict(values)[0]
        flowers = ["setosa", "versicolor", "virginica"]
        return {"prediction": flowers[prediction]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model": "Logistic Regression",
        "features": 4,
        "classes": ["setosa", "versicolor", "virginica"]
    }
