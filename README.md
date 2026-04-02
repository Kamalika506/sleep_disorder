# 🌙 Sleep Health AI - End-to-End Prediction System

This project is a full-stack Machine Learning application that predicts sleep disorders using lifestyle and health data. It features a FastAPI backend, a Streamlit frontend, and SQLite persistence.

## 📁 Project Structure
```text
/sleep-ml-models
├── backend/
│   ├── main.py          # FastAPI Application
│   └── database.py      # SQLite Database Utilities
├── frontend/
│   └── app.py           # Streamlit Frontend
├── model/
│   └── model.pkl        # Serialized ML Pipeline
├── database/
│   └── sleep_health.db  # Generated SQLite Database
├── export_model.py      # Script to train/save the model
├── requirements.txt     # Python Dependencies
└── README.md            # You are here
```

## 🚀 How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Export the Model (One-time)
If `model/model.pkl` doesn't exist:
```bash
python export_model.py
```

### 3. Start the Backend (FastAPI)
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### 4. Start the Frontend (Streamlit)
Open a new terminal and run:
```bash
streamlit run frontend/app.py
```
Access the app at `http://localhost:8501`.

## 🌐 Deployment Guide

### Deployment: FastAPI (Backend) → [Render](https://render.com/)
1. Create a new "Web Service" on Render.
2. Connect your GitHub repository.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`

### Deployment: Streamlit (Frontend) → [Streamlit Cloud](https://streamlit.io/cloud)
1. Push your code to GitHub.
2. Sign in to Streamlit Cloud.
3. Create a new app and select the `frontend/app.py` file.
4. Add the `API_URL` secret (address of your deployed Render backend).

## 🛠️ Built With
- **Frontend**: Streamlit, Plotly
- **Backend**: FastAPI, Pydantic
- **Database**: SQLite
- **ML**: Scikit-Learn, Imbalanced-Learn (SMOTE), Joblib

---
*Created for senior academic submission and professional portfolio.*
