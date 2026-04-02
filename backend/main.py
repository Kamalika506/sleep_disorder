from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
from typing import List, Optional
from datetime import datetime
from backend.database import init_db, save_prediction, get_history

# Initialize FastAPI
app = FastAPI(title="Sleep Disorder Detection API")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Database
init_db()

# Project Root Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model.pkl')

# Load Model
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    else:
        print(f"CRITICAL: Model file not found at {MODEL_PATH}")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Pydantic Schema
class HealthInput(BaseModel):
    Gender: str
    Age: int
    Occupation: str
    Sleep_Duration: float
    Quality_of_Sleep: int
    Physical_Activity_Level: int
    Stress_Level: int
    BMI_Category: str
    Heart_Rate: int
    Daily_Steps: int
    Systolic: int
    Diastolic: int

# Endpoints
@app.get("/")
def home():
    return {"message": "Sleep Disorder Detection API is running!"}

@app.post("/predict")
async def predict(input_data: HealthInput, request: Request):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    
    # Log incoming request
    payload = await request.json()
    print(f"DEBUG: Incoming payload: {payload}")
    
    # Preprocess (Convert to DataFrame for prediction)
    # Using lists for DataFrame construction is standard
    data_for_df = {
        'Gender': [input_data.Gender],
        'Age': [input_data.Age],
        'Occupation': [input_data.Occupation],
        'Sleep Duration': [input_data.Sleep_Duration],
        'Quality of Sleep': [input_data.Quality_of_Sleep],
        'Physical Activity Level': [input_data.Physical_Activity_Level],
        'Stress Level': [input_data.Stress_Level],
        'BMI Category': [input_data.BMI_Category],
        'Heart Rate': [input_data.Heart_Rate],
        'Daily Steps': [input_data.Daily_Steps],
        'Systolic': [input_data.Systolic],
        'Diastolic': [input_data.Diastolic]
    }
    
    # Create Scalar Version for DB
    data_for_db = {k: v[0] for k, v in data_for_df.items()}
    
    input_df = pd.DataFrame(data_for_df)
    
    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        confidence = float(np.max(probabilities))
        
        # Save to DB (Using scalar values)
        save_prediction(data_for_db, prediction, confidence)
        
        print(f"DEBUG: Prediction: {prediction}, Confidence: {confidence}")
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        print(f"DEBUG: Prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/history")
def history():
    return get_history()

