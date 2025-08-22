from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
from typing import Literal

from model import SimpleNaiveBayes

app = FastAPI()
templates = Jinja2Templates(directory="templates")

with open('naive_bayes_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('The_Cancer_data_1500_V2.csv')

class CancerInput(BaseModel):
    age: int
    gender: Literal['Male', 'Female']
    bmi: float
    smoking: Literal['Yes', 'No']
    genetic_risk: Literal['Low', 'Medium', 'High']
    physical_activity: float
    alcohol_intake: float
    cancer_history: Literal['Yes', 'No']

@app.get('/')
async def home(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})

@app.post('/predict')
async def predict(
    request: Request,
    age: int = Form(...),
    gender: str = Form(...),
    bmi: float = Form(...),
    smoking: str = Form(...),
    genetic_risk: str = Form(...),
    physical_activity: float = Form(...),
    alcohol_intake: float = Form(...),
    cancer_history: str = Form(...)
):
    input_data = CancerInput(
        age=age,
        gender=gender,
        bmi=bmi,
        smoking=smoking,
        genetic_risk=genetic_risk,
        physical_activity=physical_activity,
        alcohol_intake=alcohol_intake,
        cancer_history=cancer_history
    )

    input_dict = input_data.dict()
    input_df = pd.DataFrame([[
        input_dict['age'],
        1 if input_dict['gender'] == 'Male' else 0,
        input_dict['bmi'],
        1 if input_dict['smoking'] == 'Yes' else 0,
        {'Low': 0, 'Medium': 1, 'High': 2}[input_dict['genetic_risk']],
        input_dict['physical_activity'],
        input_dict['alcohol_intake'],
        1 if input_dict['cancer_history'] == 'Yes' else 0
    ]],
    columns=['Age', 'Gender', 'BMI', 'Smoking', 'GeneticRisk', 'PhysicalActivity', 'AlcoholIntake', 'CancerHistory'])

    prediction = model.predict(input_df)
    cancer_result = "Yes" if prediction[0] == 1 else "No"

    return templates.TemplateResponse('index.html', {
        'request': request,
        'prediction_text': f"Cancer Risk: {cancer_result}"
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)